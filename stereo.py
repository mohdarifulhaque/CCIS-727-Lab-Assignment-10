"""Rectified stereo: block matching, metric depth, and evaluation.

SSD and SAD are implemented here. StereoBM and StereoSGBM are OpenCV's.
The depth formula is the one published with the Middlebury 2014 calibration:

    Z = f * B / (d + doffs)

with f in pixels, B and Z in the same length unit, and doffs = cx1 - cx0.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

# calib.txt allows d = 0 .. ndisp-1 (65 levels). OpenCV requires the
# disparity count to be a multiple of 16, and ground truth on this pair
# never exceeds vmax = 55, so every method searches the same legal range.
DMIN = 0
DMAX = 64  # exclusive; disparities 0, 1, ..., 63


@dataclass
class Calibration:
    f: float
    cx0: float
    cy0: float
    cx1: float
    cy1: float
    doffs: float
    baseline_mm: float
    width: int
    height: int
    ndisp: int
    isint: int
    vmin: float
    vmax: float
    dyavg: float
    dymax: float

    @property
    def baseline_m(self) -> float:
        return self.baseline_mm / 1000.0

    @property
    def k0(self) -> np.ndarray:
        return np.array([[self.f, 0.0, self.cx0], [0.0, self.f, self.cy0], [0.0, 0.0, 1.0]])


@dataclass
class MatchResult:
    name: str
    disparity: np.ndarray  # float32, nan where the matcher rejects the pixel
    runtime_s: float
    parameters: dict


def read_pfm(path: str | bytes) -> np.ndarray:
    """Read a Middlebury .pfm disparity map (little-endian when scale < 0)."""
    with open(path, "rb") as handle:
        header = handle.readline().decode("ascii").rstrip()
        if header not in ("PF", "Pf"):
            raise ValueError(f"Not a PFM file: {header!r}")
        dim_line = handle.readline().decode("ascii").strip()
        while dim_line.startswith("#"):
            dim_line = handle.readline().decode("ascii").strip()
        width, height = (int(v) for v in dim_line.split())
        scale = float(handle.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        count = width * height * (3 if header == "PF" else 1)
        data = np.fromfile(handle, dtype=endian + "f", count=count)
        if data.size != count:
            raise ValueError(f"PFM ended early in {path}")
        shape = (height, width, 3) if header == "PF" else (height, width)
        # PFM stores the bottom row first.
        return np.flipud(data.reshape(shape)).astype(np.float32)


def parse_calib(path: str) -> Calibration:
    values: dict[str, float] = {}
    matrices: dict[str, np.ndarray] = {}
    with open(path, encoding="ascii") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or "=" not in line:
                continue
            key, rest = line.split("=", 1)
            key = key.strip()
            rest = rest.strip()
            if rest.startswith("["):
                rows = rest[1:-1].split(";")
                matrices[key] = np.array([[float(v) for v in row.split()] for row in rows], dtype=np.float64)
            else:
                values[key] = float(rest)
    cam0 = matrices["cam0"]
    cam1 = matrices["cam1"]
    doffs = float(values["doffs"])
    cx_gap = float(cam1[0, 2] - cam0[0, 2])
    if abs(cx_gap - doffs) > 0.02:
        raise ValueError(f"doffs {doffs} does not match cx1 - cx0 = {cx_gap}")
    return Calibration(
        f=float(cam0[0, 0]),
        cx0=float(cam0[0, 2]),
        cy0=float(cam0[1, 2]),
        cx1=float(cam1[0, 2]),
        cy1=float(cam1[1, 2]),
        doffs=doffs,
        baseline_mm=float(values["baseline"]),
        width=int(values["width"]),
        height=int(values["height"]),
        ndisp=int(values["ndisp"]),
        isint=int(values.get("isint", 0)),
        vmin=float(values.get("vmin", 0)),
        vmax=float(values.get("vmax", values["ndisp"])),
        dyavg=float(values.get("dyavg", 0)),
        dymax=float(values.get("dymax", 0)),
    )


def to_gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _pointwise(delta: np.ndarray, kind: str) -> np.ndarray:
    if kind == "ssd":
        return delta * delta
    if kind == "sad":
        return np.abs(delta)
    raise ValueError(kind)


def _window_cost(ref: np.ndarray, other: np.ndarray, disparity: int, window: int, kind: str, reference_on_left: bool) -> np.ndarray:
    """Aggregate SSD or SAD for one disparity.

    Left reference: the corresponding right pixel is at x - disparity.
    Right reference: the corresponding left pixel is at x + disparity.
    Costs are finite only where the whole window sits in the overlap.
    """
    height, width = ref.shape
    radius = window // 2
    diff = np.zeros((height, width), np.float32)
    if reference_on_left:
        if disparity == 0:
            diff[:, :] = _pointwise(ref - other, kind)
            x0, x1 = radius, width - radius
        else:
            diff[:, disparity:] = _pointwise(ref[:, disparity:] - other[:, : width - disparity], kind)
            x0, x1 = disparity + radius, width - radius
    else:
        if disparity == 0:
            diff[:, :] = _pointwise(ref - other, kind)
            x0, x1 = radius, width - radius
        else:
            diff[:, : width - disparity] = _pointwise(ref[:, : width - disparity] - other[:, disparity:], kind)
            x0, x1 = radius, width - disparity - radius

    summed = cv2.boxFilter(
        diff,
        ddepth=cv2.CV_32F,
        ksize=(window, window),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    valid = np.zeros((height, width), np.bool_)
    y0, y1 = radius, height - radius
    if x1 > x0 and y1 > y0:
        valid[y0:y1, x0:x1] = True
    summed = np.where(valid, summed, np.float32(np.inf))
    return summed


def _winners(costs: np.ndarray, dmin: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Winner-take-all plus a three-point parabola in disparity."""
    height, width = costs.shape[1:]
    best_index = np.argmin(costs, axis=0)
    rows, cols = np.indices((height, width))
    best_cost = costs[best_index, rows, cols]
    valid = np.isfinite(best_cost)

    costs[best_index, rows, cols] = np.float32(np.inf)
    second = np.min(costs, axis=0)
    costs[best_index, rows, cols] = best_cost

    disp = (dmin + best_index).astype(np.float32)
    disp[~valid] = np.nan

    lower = np.clip(best_index - 1, 0, costs.shape[0] - 1)
    upper = np.clip(best_index + 1, 0, costs.shape[0] - 1)
    cost_minus = costs[lower, rows, cols]
    cost_plus = costs[upper, rows, cols]
    delta = np.zeros((height, width), np.float32)
    interior = valid & (best_index > 0) & (best_index < costs.shape[0] - 1)
    if np.any(interior):
        denom = cost_minus[interior] - 2.0 * best_cost[interior] + cost_plus[interior]
        good = np.isfinite(denom) & (denom > 1e-3)
        refined = np.zeros(int(interior.sum()), np.float32)
        refined[good] = 0.5 * (cost_minus[interior][good] - cost_plus[interior][good]) / denom[good]
        np.clip(refined, -1.0, 1.0, out=refined)
        delta[interior] = refined
    disp_sub = disp + delta
    disp_sub[~valid] = np.nan
    return disp, disp_sub, valid


def block_match(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    window: int,
    kind: str,
    dmin: int = DMIN,
    dmax: int = DMAX,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return integer disparity, subpixel disparity, and search time in seconds.

    Both maps are float32 and use NaN outside the searchable overlap.
    Subpixel values come from a parabola fit to the costs at d-1, d, and d+1.
    """
    if window % 2 != 1 or window < 3:
        raise ValueError("window must be an odd integer >= 3")
    ref = left_gray.astype(np.float32)
    other = right_gray.astype(np.float32)
    count = dmax - dmin
    costs = np.empty((count, ref.shape[0], ref.shape[1]), np.float32)
    start = time.perf_counter()
    for index, disparity in enumerate(range(dmin, dmax)):
        costs[index] = _window_cost(ref, other, disparity, window, kind, reference_on_left=True)
    integer, subpixel, _valid = _winners(costs, dmin)
    elapsed = time.perf_counter() - start
    return integer, subpixel, elapsed


def match_right(left_gray: np.ndarray, right_gray: np.ndarray, window: int, kind: str, dmin: int = DMIN, dmax: int = DMAX) -> tuple[np.ndarray, float]:
    ref = right_gray.astype(np.float32)
    other = left_gray.astype(np.float32)
    count = dmax - dmin
    costs = np.empty((count, ref.shape[0], ref.shape[1]), np.float32)
    start = time.perf_counter()
    for index, disparity in enumerate(range(dmin, dmax)):
        costs[index] = _window_cost(ref, other, disparity, window, kind, reference_on_left=False)
    integer, _sub, _valid = _winners(costs, dmin)
    return integer, time.perf_counter() - start


def left_right_mask(disp_left: np.ndarray, disp_right: np.ndarray, tolerance: float = 1.0) -> np.ndarray:
    """Keep pixels whose right-image match agrees within `tolerance` pixels."""
    height, width = disp_left.shape
    rows, cols = np.indices((height, width))
    finite = np.isfinite(disp_left)
    shifted = np.zeros((height, width), np.float32)
    shifted[finite] = disp_left[finite]
    partner = np.rint(cols - shifted).astype(np.int32)
    ok = finite & (partner >= 0) & (partner < width)
    agreed = np.zeros((height, width), np.bool_)
    if np.any(ok):
        other = disp_right[rows[ok], partner[ok]]
        agreed[ok] = np.isfinite(other) & (np.abs(disp_left[ok] - other) <= tolerance)
    return agreed


def apply_mask(disparity: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out = disparity.astype(np.float32).copy()
    out[~keep] = np.nan
    return out


def opencv_disparity(matcher, left_u8: np.ndarray, right_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Run an OpenCV matcher and convert the documented 4-bit fixed point scale.

    OpenCV's block matchers return disparity * 16 as int16. Invalid pixels are negative.
    """
    start = time.perf_counter()
    raw = matcher.compute(left_u8, right_u8)
    elapsed = time.perf_counter() - start
    disparity = raw.astype(np.float32) / 16.0
    disparity[raw <= 0] = np.nan
    return disparity, raw, elapsed


def make_stereo_bm(window: int, disparities: int = DMAX - DMIN) -> cv2.StereoBM:
    matcher = cv2.StereoBM_create(numDisparities=disparities, blockSize=window)
    matcher.setMinDisparity(DMIN)
    matcher.setPreFilterSize(9)
    matcher.setPreFilterCap(31)
    matcher.setTextureThreshold(10)
    matcher.setUniquenessRatio(10)
    matcher.setSpeckleWindowSize(100)
    matcher.setSpeckleRange(2)
    if hasattr(matcher, "setDisp12MaxDiff"):
        matcher.setDisp12MaxDiff(1)
    return matcher


def make_stereo_sgbm(window: int, disparities: int = DMAX - DMIN) -> cv2.StereoSGBM:
    channels = 1
    matcher = cv2.StereoSGBM_create(
        minDisparity=DMIN,
        numDisparities=disparities,
        blockSize=window,
        P1=8 * channels * window * window,
        P2=32 * channels * window * window,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM,
    )
    return matcher


def disparity_to_depth(disparity: np.ndarray, f: float, baseline_m: float, doffs: float) -> np.ndarray:
    """Metric depth. Non-finite, non-positive, and non-positive (d + doffs) stay NaN."""
    disparity = np.asarray(disparity, dtype=np.float64)
    depth = np.full(disparity.shape, np.nan, dtype=np.float64)
    denom = disparity + doffs
    keep = np.isfinite(disparity) & (disparity > 0) & (denom > 0)
    depth[keep] = (f * baseline_m) / denom[keep]
    return depth


def backproject(
    disparity: np.ndarray,
    color_rgb: np.ndarray,
    calib: Calibration,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project valid pixels with the left rectified intrinsics.

    Camera frame: +X right, +Y down, +Z forward. Units are meters.
    Pixel indices are the same coordinates as cx and cy in calib.txt.
    """
    depth = disparity_to_depth(disparity, calib.f, calib.baseline_m, calib.doffs)
    rows, cols = np.indices(disparity.shape)
    keep = np.isfinite(depth)
    z = depth[keep]
    x = (cols[keep].astype(np.float64) - calib.cx0) * z / calib.f
    y = (rows[keep].astype(np.float64) - calib.cy0) * z / calib.f
    points = np.stack([x, y, z], axis=1).astype(np.float32)
    colors = color_rgb[keep].astype(np.uint8)
    return points, colors


def write_ply(path: str, points: np.ndarray, colors: np.ndarray) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment units meters\n"
        "comment frame left rectified camera, OpenCV / Middlebury convention\n"
        "comment +X right, +Y down, +Z forward\n"
        f"element vertex {points.shape[0]}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    record = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    table = np.empty(points.shape[0], dtype=record)
    table["x"] = points[:, 0]
    table["y"] = points[:, 1]
    table["z"] = points[:, 2]
    table["red"] = colors[:, 0]
    table["green"] = colors[:, 1]
    table["blue"] = colors[:, 2]
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        table.tofile(handle)


def reference_valid(gt: np.ndarray, nocc: np.ndarray) -> np.ndarray:
    """Non-occluded pixels: mask0nocc == 255, with finite positive ground truth.

    In this Middlebury mask, 255 is non-occluded, 128 is occluded but still has
    ground truth, and 0 has no ground truth.
    """
    return (nocc == 255) & np.isfinite(gt) & (gt > 0)


def accepted(disparity: np.ndarray) -> np.ndarray:
    return np.isfinite(disparity) & (disparity > 0)


def evaluate(disparity: np.ndarray, gt: np.ndarray, ref_valid: np.ndarray, f: float, baseline_m: float, doffs: float) -> dict:
    """MAE on accepted pixels, plus a failure-aware error rate that counts rejections."""
    ok = ref_valid & accepted(disparity)
    n_ref = int(ref_valid.sum())
    n_ok = int(ok.sum())
    if n_ok == 0 or n_ref == 0:
        raise RuntimeError("Evaluation mask is empty.")
    err = np.abs(disparity[ok].astype(np.float64) - gt[ok].astype(np.float64))
    # Unmatched reference-valid pixels stay at +inf so they count as errors.
    fail_err = np.full(n_ref, np.inf, dtype=np.float64)
    fail_err[ok[ref_valid]] = np.abs(
        disparity[ref_valid][ok[ref_valid]].astype(np.float64) - gt[ref_valid][ok[ref_valid]].astype(np.float64)
    )

    z_est = disparity_to_depth(disparity, f, baseline_m, doffs)
    z_gt = disparity_to_depth(gt, f, baseline_m, doffs)
    depth_ok = ok & np.isfinite(z_est) & np.isfinite(z_gt)
    depth_mae = float(np.mean(np.abs(z_est[depth_ok] - z_gt[depth_ok]))) if np.any(depth_ok) else float("nan")

    def rate(threshold: float, aware: bool) -> float:
        if aware:
            return float(np.mean(fail_err > threshold))
        return float(np.mean(err > threshold))

    return {
        "ref_pixels": n_ref,
        "accepted_pixels": n_ok,
        "coverage": n_ok / n_ref,
        "mae_px": float(np.mean(err)),
        "medae_px": float(np.median(err)),
        "bad2": rate(2.0, aware=False),
        "bad2_failaware": rate(2.0, aware=True),
        "bad1": rate(1.0, aware=False),
        "bad05": rate(0.5, aware=False),
        "bad05_failaware": rate(0.5, aware=True),
        "depth_mae_m": depth_mae,
        "depth_pixels": int(depth_ok.sum()),
    }


def hand_calculation() -> dict:
    """Depth for f = 800 px, B = 0.12 m, and the one-pixel finite difference."""
    f = 800.0
    baseline = 0.12
    doffs = 0.0

    def z(d: float) -> float:
        return float(disparity_to_depth(np.array([d]), f, baseline, doffs)[0])

    return {
        "f_px": f,
        "baseline_m": baseline,
        "doffs_px": doffs,
        "z_24_m": z(24),
        "z_12_m": z(12),
        "z_25_m": z(25),
        "z_13_m": z(13),
        "finite_diff_24_m": z(24) - z(25),
        "finite_diff_12_m": z(12) - z(13),
        "derivative_24_m": f * baseline / (24.0**2),
        "derivative_12_m": f * baseline / (12.0**2),
    }


def self_test() -> None:
    """A known horizontal shift must come back as that disparity, and Z = fB/d."""
    rng = np.random.default_rng(0)
    height, width = 80, 140
    left = rng.integers(0, 256, size=(height, width), dtype=np.uint8).astype(np.float32)
    true_d = 12
    right = np.zeros_like(left)
    right[:, : width - true_d] = left[:, true_d:]

    for kind in ("ssd", "sad"):
        integer, subpixel, _elapsed = block_match(left, right, window=5, kind=kind, dmin=0, dmax=20)
        region = integer[8:72, 24:100]
        if not np.all(region == true_d):
            raise AssertionError(f"{kind} recovered {np.unique(region)} instead of {true_d}")
        sub_region = subpixel[8:72, 24:100]
        if np.nanmax(np.abs(sub_region - true_d)) > 0.35:
            raise AssertionError(f"{kind} subpixel drifted: max {np.nanmax(np.abs(sub_region - true_d))}")
        right_disp, _ = match_right(left, right, window=5, kind=kind, dmin=0, dmax=20)
        keep = left_right_mask(integer, right_disp, tolerance=1.0)
        if np.mean(keep[8:72, 24:100]) < 0.99:
            raise AssertionError(f"{kind} left-right check rejected a perfect shift")

    numbers = hand_calculation()
    if abs(numbers["z_24_m"] - 4.0) > 1e-9 or abs(numbers["z_12_m"] - 8.0) > 1e-9:
        raise AssertionError(f"hand calculation failed: {numbers}")
    # One-pixel finite difference, worked by hand: 800*0.12*(1/24 - 1/25) = 0.16
    if abs(numbers["finite_diff_24_m"] - 0.16) > 1e-9:
        raise AssertionError(numbers["finite_diff_24_m"])
    if abs(numbers["finite_diff_12_m"] - (8.0 - 96.0 / 13.0)) > 1e-9:
        raise AssertionError(numbers["finite_diff_12_m"])
    print("Self-test passed: SSD/SAD recover a 12 px shift, and Z(24)=4 m, Z(12)=8 m.")
