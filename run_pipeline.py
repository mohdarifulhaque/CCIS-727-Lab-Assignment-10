"""Run the Piano stereo experiment and write maps, metrics, and a PLY cloud."""

from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stereo
from download_data import ensure_piano

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def show_disparity(axis, disparity: np.ndarray, title: str, vmax: float) -> None:
    masked = np.ma.masked_invalid(disparity.astype(np.float32))
    cmap = plt.cm.turbo.copy()
    cmap.set_bad("#d9d9d9")
    image = axis.imshow(masked, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    axis.set_title(title)
    axis.axis("off")
    return image


def subset_stats(disparity: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    count = int(mask.sum())
    if count == 0:
        return {"pixels": 0, "coverage": None, "mae_px": None}
    ok = mask & stereo.accepted(disparity)
    mae = float(np.mean(np.abs(disparity[ok] - gt[ok]))) if np.any(ok) else None
    return {"pixels": count, "coverage": float(ok.sum() / count), "mae_px": mae}


def choose_crop(score: np.ndarray, support: np.ndarray, size: int, stride: int, prefer: str, min_fraction: float):
    height, width = score.shape
    best_val = None
    best = None
    for y in range(0, height - size + 1, stride):
        for x in range(0, width - size + 1, stride):
            sup = support[y : y + size, x : x + size]
            if float(sup.mean()) < min_fraction:
                continue
            values = score[y : y + size, x : x + size][sup]
            if values.size == 0 or not np.isfinite(values).any():
                continue
            value = float(np.nanmean(values))
            if best_val is None or (prefer == "min" and value < best_val) or (prefer == "max" and value > best_val):
                best_val = value
                best = {"x": int(x), "y": int(y), "size": int(size), "score": value}
    if best is None:
        raise RuntimeError("No crop satisfied the support constraint.")
    return best


def blank_box(support: np.ndarray, box: dict, pad: int = 24) -> np.ndarray:
    out = support.copy()
    y0 = max(0, box["y"] - pad)
    x0 = max(0, box["x"] - pad)
    y1 = min(out.shape[0], box["y"] + box["size"] + pad)
    x1 = min(out.shape[1], box["x"] + box["size"] + pad)
    out[y0:y1, x0:x1] = False
    return out


def capped_error(disparity: np.ndarray, gt: np.ndarray, ref_valid: np.ndarray, cap: float = 5.0) -> np.ndarray:
    err = np.abs(disparity.astype(np.float64) - gt.astype(np.float64))
    err[~stereo.accepted(disparity)] = cap
    err[~ref_valid] = np.nan
    return err


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    stereo.self_test()
    piano = ensure_piano()

    left_bgr = cv2.imread(str(piano / "im0.png"), cv2.IMREAD_COLOR)
    right_bgr = cv2.imread(str(piano / "im1.png"), cv2.IMREAD_COLOR)
    nocc = cv2.imread(str(piano / "mask0nocc.png"), cv2.IMREAD_GRAYSCALE)
    gt = stereo.read_pfm(str(piano / "disp0GT.pfm"))
    calib = stereo.parse_calib(str(piano / "calib.txt"))
    if left_bgr is None or right_bgr is None or nocc is None:
        raise RuntimeError("Failed to read the Piano images.")
    if (left_bgr.shape[1], left_bgr.shape[0]) != (calib.width, calib.height):
        raise RuntimeError(f"Image size {left_bgr.shape} does not match calib {calib.width}x{calib.height}.")
    if gt.shape != nocc.shape:
        raise RuntimeError("Ground truth and mask sizes differ.")

    left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
    right_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)
    left_u8 = stereo.to_gray(left_bgr)
    right_u8 = stereo.to_gray(right_bgr)
    left_f = left_u8.astype(np.float32)
    right_f = right_u8.astype(np.float32)

    ref_valid = stereo.reference_valid(gt, nocc)
    print(
        f"Image {calib.width}x{calib.height}, f={calib.f:.3f} px, "
        f"B={calib.baseline_mm:.3f} mm, doffs={calib.doffs:.3f} px, "
        f"reference-valid {int(ref_valid.sum())} px ({100 * ref_valid.mean():.1f}% of the image)."
    )

    maps: dict[str, np.ndarray] = {}
    rows: list[dict] = []

    def record(name: str, disparity: np.ndarray, runtime_s: float, parameters: dict) -> None:
        stats = stereo.evaluate(disparity, gt, ref_valid, calib.f, calib.baseline_m, calib.doffs)
        row = {
            "name": name,
            "runtime_s": runtime_s,
            **stats,
            "parameters": parameters,
        }
        rows.append(row)
        maps[name] = disparity
        print(
            f"{name:16s}  t={runtime_s:7.3f}s  cov={100 * stats['coverage']:6.2f}%  "
            f"MAE={stats['mae_px']:.3f} px  bad2={100 * stats['bad2']:.2f}%  "
            f"bad2+fail={100 * stats['bad2_failaware']:.2f}%  "
            f"bad0.5+fail={100 * stats['bad05_failaware']:.2f}%  "
            f"Zmae={1000 * stats['depth_mae_m']:.1f} mm"
        )

    custom = {}
    for kind in ("ssd", "sad"):
        for window in (5, 11):
            print(f"Matching {kind.upper()} window {window}...")
            integer, subpixel, t_left = stereo.block_match(left_f, right_f, window, kind)
            right_disp, t_right = stereo.match_right(left_f, right_f, window, kind)
            custom[(kind, window)] = {
                "integer": integer,
                "subpixel": subpixel,
                "t_left": t_left,
                "t_right": t_right,
                "lr": stereo.left_right_mask(integer, right_disp, tolerance=1.0),
                "lr_sub": stereo.left_right_mask(subpixel, right_disp, tolerance=1.0),
            }

    for kind, label in (("ssd", "SSD"), ("sad", "SAD")):
        for window in (5, 11):
            pack = custom[(kind, window)]
            base = {
                "method": kind,
                "window": window,
                "dmin": stereo.DMIN,
                "dmax_exclusive": stereo.DMAX,
                "gray": "opencv BGR to gray",
            }
            record(f"{label}-{window}", pack["integer"], pack["t_left"], {**base, "lr": False, "subpixel": False})
            record(
                f"{label}-{window}-LR",
                stereo.apply_mask(pack["integer"], pack["lr"]),
                pack["t_left"] + pack["t_right"],
                {**base, "lr": True, "lr_tolerance_px": 1.0, "subpixel": False},
            )
    ssd11 = custom[("ssd", 11)]
    record(
        "SSD-11-LR-sub",
        stereo.apply_mask(ssd11["subpixel"], ssd11["lr_sub"]),
        ssd11["t_left"] + ssd11["t_right"],
        {
            "method": "ssd",
            "window": 11,
            "dmin": stereo.DMIN,
            "dmax_exclusive": stereo.DMAX,
            "lr": True,
            "lr_tolerance_px": 1.0,
            "subpixel": "parabola on costs at d-1, d, d+1",
            "note": "Search is the SSD-11 volume; the parabola does not rerun it.",
        },
    )

    bm_params_common = {
        "numDisparities": stereo.DMAX - stereo.DMIN,
        "minDisparity": stereo.DMIN,
        "preFilterSize": 9,
        "preFilterCap": 31,
        "textureThreshold": 10,
        "uniquenessRatio": 10,
        "speckleWindowSize": 100,
        "speckleRange": 2,
        "disp12MaxDiff": 1,
        "scale": "OpenCV int16 disparity / 16",
    }
    sgbm_params_common = {
        "minDisparity": stereo.DMIN,
        "numDisparities": stereo.DMAX - stereo.DMIN,
        "disp12MaxDiff": 1,
        "uniquenessRatio": 10,
        "speckleWindowSize": 100,
        "speckleRange": 2,
        "preFilterCap": 31,
        "mode": "STEREO_SGBM_MODE_SGBM",
        "P1": "8 * window^2",
        "P2": "32 * window^2",
        "scale": "OpenCV int16 disparity / 16",
    }
    for window in (5, 11):
        print(f"Matching OpenCV BM and SGBM window {window}...")
        bm = stereo.make_stereo_bm(window)
        disp, raw, elapsed = stereo.opencv_disparity(bm, left_u8, right_u8)
        positive = raw > 0
        if np.any(positive):
            ratio = float(np.median(disp[positive]) / max(np.median(gt[ref_valid]), 1e-6))
            if not 0.4 <= ratio <= 2.5:
                raise RuntimeError(f"OpenCV disparity scale looks wrong (median ratio {ratio:.3f}). Raw median {np.median(raw[positive]):.1f}")
        record(f"BM-{window}", disp, elapsed, {**bm_params_common, "window": window})

        sgbm = stereo.make_stereo_sgbm(window)
        disp, raw, elapsed = stereo.opencv_disparity(sgbm, left_u8, right_u8)
        record(
            f"SGBM-{window}",
            disp,
            elapsed,
            {**sgbm_params_common, "window": window, "P1_value": 8 * window * window, "P2_value": 32 * window * window},
        )

    # Prefer the method that misses the fewest reference-valid pixels at 0.5 px,
    # which is the full-resolution Middlebury "error > 2 px" threshold at quarter size.
    selected = min(rows, key=lambda row: (row["bad05_failaware"], row["mae_px"], -row["coverage"]))
    selected_name = selected["name"]
    selected_disp = maps[selected_name]
    print(f"Reconstruction uses {selected_name}.")

    depth = stereo.disparity_to_depth(selected_disp, calib.f, calib.baseline_m, calib.doffs)
    points, colors = stereo.backproject(selected_disp, left_rgb, calib)
    ply_path = RESULTS / "piano_cloud.ply"
    stereo.write_ply(str(ply_path), points, colors)
    print(f"Wrote {ply_path.name} with {points.shape[0]} points.")

    np.save(RESULTS / "disparity_selected.npy", selected_disp.astype(np.float32))
    np.save(RESULTS / "depth_selected.npy", depth.astype(np.float32))

    gray_f = left_f
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    texture_cut = float(np.percentile(grad[ref_valid], 20))
    low_tex = ref_valid & (grad <= texture_cut)
    high_tex = ref_valid & (grad > texture_cut)

    gt_gx = cv2.Sobel(np.nan_to_num(gt, nan=0.0), cv2.CV_32F, 1, 0, ksize=3)
    gt_gy = cv2.Sobel(np.nan_to_num(gt, nan=0.0), cv2.CV_32F, 0, 1, ksize=3)
    gt_grad = cv2.magnitude(gt_gx, gt_gy)
    edge = ref_valid & (gt_grad >= 2.0)
    flat = ref_valid & (gt_grad < 0.5)

    breakdown = {}
    for name in rows:
        key = name["name"]
        breakdown[key] = {
            "low_texture": subset_stats(maps[key], gt, low_tex),
            "high_texture": subset_stats(maps[key], gt, high_tex),
            "gt_edge": subset_stats(maps[key], gt, edge),
            "gt_flat": subset_stats(maps[key], gt, flat),
        }

    occluded = (nocc == 128) & np.isfinite(gt) & (gt > 0)
    no_gt = nocc == 0
    ssd5 = maps["SSD-5"]
    ssd11 = maps["SSD-11"]
    ssd11_lr = maps["SSD-11-LR"]

    def _region_behavior(disparity: np.ndarray, region: np.ndarray) -> dict:
        if not np.any(region):
            return {"pixels": 0}
        ok = stereo.accepted(disparity) & region
        comparable = ok & np.isfinite(gt)
        mae = float(np.mean(np.abs(disparity[comparable] - gt[comparable]))) if np.any(comparable) else None
        return {
            "pixels": int(region.sum()),
            "accepted_fraction": float(ok.sum() / region.sum()),
            "mae_px": mae,
        }

    occlusion_stats = {
        "mask_255_non_occluded": int((nocc == 255).sum()),
        "mask_128_occluded_with_gt": int(occluded.sum()),
        "mask_0_no_gt": int(no_gt.sum()),
        "SSD-5_on_occluded": _region_behavior(ssd5, occluded),
        "SSD-11_on_occluded": _region_behavior(ssd11, occluded),
        "SSD-11-LR_on_occluded": _region_behavior(ssd11_lr, occluded),
        "SGBM-5_on_occluded": _region_behavior(maps["SGBM-5"], occluded),
        "SSD-5_on_no_gt": _region_behavior(ssd5, no_gt),
        "SSD-11-LR_on_no_gt": _region_behavior(ssd11_lr, no_gt),
        "SGBM-5_on_no_gt": _region_behavior(maps["SGBM-5"], no_gt),
    }

    interior = ref_valid.copy()
    interior[:, :90] = False
    interior[:, -15:] = False
    interior[:15, :] = False
    interior[-15:, :] = False
    high_support = interior & (grad >= float(np.median(grad[interior])))
    low_support = interior & (grad <= texture_cut)
    err5 = capped_error(ssd5, gt, ref_valid)
    err11 = capped_error(ssd11_lr, gt, ref_valid)
    success = choose_crop(err11, high_support & stereo.accepted(ssd11_lr), size=110, stride=8, prefer="min", min_fraction=0.85)
    low_box_support = low_support.copy()
    low_box = choose_crop(err5, low_box_support, size=110, stride=8, prefer="max", min_fraction=0.35)
    repetitive_support = blank_box(high_support, success)
    repetitive_support = blank_box(repetitive_support, low_box)
    repetitive = choose_crop(err5, repetitive_support, size=110, stride=8, prefer="max", min_fraction=0.7)
    border_scores = []
    for y in range(0, gt.shape[0] - 110, 8):
        border_scores.append((float(np.mean(ref_valid[y : y + 110, 0:110])), y))
    border_y = max(border_scores)[1]
    border = {"x": 0, "y": int(border_y), "size": 110, "score": float(max(border_scores)[0])}
    crops = {
        "textured_success": success,
        "low_texture": low_box,
        "textured_high_error": repetitive,
        "left_boundary": border,
    }
    for box in crops.values():
        sl = (slice(box["y"], box["y"] + box["size"]), slice(box["x"], box["x"] + box["size"]))
        region = ref_valid[sl]
        box["SSD-5"] = subset_stats(maps["SSD-5"][sl], gt[sl], region)
        box["SSD-11-LR"] = subset_stats(maps["SSD-11-LR"][sl], gt[sl], region)

    median_d = float(np.median(gt[ref_valid]))
    sensitivity = {}
    for label, disparity_value in (
        ("near_p90", float(np.percentile(gt[ref_valid], 90))),
        ("median", median_d),
        ("far_p10", float(np.percentile(gt[ref_valid], 10))),
    ):
        denom = disparity_value + calib.doffs
        z = calib.f * calib.baseline_m / denom
        dz = calib.f * calib.baseline_m / (denom ** 2)
        sensitivity[label] = {"disparity_px": disparity_value, "z_m": z, "one_px_dz_m": dz}

    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "matplotlib": matplotlib.__version__,
    }
    payload = {
        "dataset": {
            "name": "Middlebury 2014 Piano, official quarter resolution (trainingQ)",
            "license": "Middlebury grants permission to use and publish the images and disparity maps; cite GCPR 2014.",
            "citation": "D. Scharstein, H. Hirschmuller, Y. Kitajima, G. Krathwohl, N. Nesic, X. Wang, and P. Westling. High-resolution stereo datasets with subpixel-accurate ground truth. GCPR 2014.",
            "files": ["im0.png", "im1.png", "calib.txt", "disp0GT.pfm", "mask0nocc.png"],
            "synthetic": False,
        },
        "calibration": {
            "f_px": calib.f,
            "cx0": calib.cx0,
            "cy0": calib.cy0,
            "cx1": calib.cx1,
            "cy1": calib.cy1,
            "doffs_px": calib.doffs,
            "baseline_mm": calib.baseline_mm,
            "baseline_m": calib.baseline_m,
            "width": calib.width,
            "height": calib.height,
            "ndisp": calib.ndisp,
            "search_dmin": stereo.DMIN,
            "search_dmax_inclusive": stereo.DMAX - 1,
            "vmin_display_only": calib.vmin,
            "vmax_display_only": calib.vmax,
            "dyavg_px": calib.dyavg,
            "dymax_px": calib.dymax,
            "frame": "+X right, +Y down, +Z forward, left rectified camera, meters",
            "pixel_origin": "top-left pixel index, the same coordinates as cx and cy",
            "depth_formula": "Z = f * B / (d + doffs), B in meters, Z in meters",
        },
        "evaluation_mask": {
            "reference_valid": "mask0nocc == 255 (non-occluded) AND disp0GT finite AND disp0GT > 0. Mask value 128 is occluded-but-measured and is reported separately, not inside this mask. Mask value 0 has no ground truth.",
            "accepted": "matcher disparity finite AND disparity > 0; LR configs also require |dL(x) - dR(x - dL)| <= 1",
            "coverage": "|accepted AND reference_valid| / |reference_valid|",
            "mae_and_plain_bad_rates": "computed only on accepted AND reference_valid",
            "failaware_rates": "computed on every reference-valid pixel; a rejected pixel counts as an error",
            "bad2_note": "Error > 2 px is the threshold required by the assignment, measured on these 707 px images. Middlebury's full-resolution bad-2.0 corresponds to 0.5 px at quarter resolution; that rate is bad05.",
            "ref_pixels": int(ref_valid.sum()),
            "image_fraction": float(ref_valid.mean()),
        },
        "texture": {
            "measure": "Sobel gradient magnitude of the left grayscale image",
            "low_texture_percentile": 20,
            "threshold": texture_cut,
            "edge_definition": "Sobel magnitude of ground-truth disparity >= 2 px",
            "flat_definition": "Sobel magnitude of ground-truth disparity < 0.5 px",
        },
        "breakdown": breakdown,
        "occlusion": occlusion_stats,
        "crops": crops,
        "sensitivity": sensitivity,
        "hand_calculation": stereo.hand_calculation(),
        "selected_for_reconstruction": selected_name,
        "selection_rule": "lowest failure-aware error rate at 0.5 px, then lowest MAE, then highest coverage",
        "point_count": int(points.shape[0]),
        "ply": str(ply_path.name),
        "results": rows,
        "versions": versions,
        "opencv_threads": int(cv2.getNumThreads()),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(jsonable(payload), indent=2), encoding="utf-8")

    fieldnames = [
        "name",
        "runtime_s",
        "coverage",
        "mae_px",
        "medae_px",
        "bad2",
        "bad2_failaware",
        "bad05",
        "bad05_failaware",
        "depth_mae_m",
        "accepted_pixels",
        "ref_pixels",
    ]
    with (RESULTS / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})

    save_figures(
        left_rgb,
        right_rgb,
        gt,
        maps,
        selected_name,
        selected_disp,
        depth,
        points,
        colors,
        crops,
        calib,
    )
    write_summary(payload)
    elapsed_note = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"Finished at {elapsed_note}. Metrics in {RESULTS / 'metrics.json'}")


def save_figures(left_rgb, right_rgb, gt, maps, selected_name, selected_disp, depth, points, colors, crops, calib) -> None:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    vmax = float(calib.vmax)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=140)
    axes[0].imshow(left_rgb)
    axes[0].set_title("Left view (reference)")
    axes[1].imshow(right_rgb)
    axes[1].set_title("Right view")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_inputs.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), dpi=140)
    panels = (
        (gt, "Ground-truth disparity"),
        (maps["SSD-5"], "SSD, window 5"),
        (maps["SSD-11-LR"], "SSD, window 11, left-right check"),
        (selected_disp, f"Selected: {selected_name}"),
    )
    image = None
    for axis, (disp, title) in zip(axes.ravel(), panels):
        image = show_disparity(axis, disp, title, vmax=vmax)
    fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.046, pad=0.02, label="Disparity (px)")
    fig.suptitle("Gray pixels were rejected or were outside the search support.", fontsize=10)
    fig.savefig(RESULTS / "fig_disparity.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=140)
    depth_show = np.ma.masked_invalid(depth)
    cmap = plt.cm.viridis.copy()
    cmap.set_bad("#d9d9d9")
    finite = depth[np.isfinite(depth)]
    lo, hi = np.percentile(finite, [1, 99])
    image = axes[0].imshow(depth_show, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    axes[0].set_title("Depth Z (m)")
    axes[0].axis("off")
    fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.02, label="Z (m)")
    invalid = ~np.isfinite(depth)
    overlay = left_rgb.copy()
    red = np.array([220, 40, 40], dtype=np.float32)
    overlay[invalid] = (0.45 * red + 0.55 * overlay[invalid]).astype(np.uint8)
    axes[1].imshow(overlay)
    axes[1].set_title("Not converted to depth (red)")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_depth_mask.png")
    plt.close(fig)

    rng = np.random.default_rng(0)
    take = points.shape[0]
    draw_n = min(take, 80000)
    choice = rng.choice(take, draw_n, replace=False)
    sample = points[choice]
    sample_rgb = colors[choice].astype(np.float32) / 255.0
    # Plot X right, Z forward, and up. The file itself keeps camera Y pointing down.
    plotted = np.column_stack([sample[:, 0], sample[:, 2], -sample[:, 1]])
    fig = plt.figure(figsize=(10, 4.6), dpi=140)
    views = (
        (16, -72, "Oblique view"),
        (8, -122, "Side view"),
    )
    lo = np.percentile(plotted, 1, axis=0)
    hi = np.percentile(plotted, 99, axis=0)
    for index, (elev, azim, title) in enumerate(views, start=1):
        axis = fig.add_subplot(1, 2, index, projection="3d")
        axis.scatter(plotted[:, 0], plotted[:, 1], plotted[:, 2], c=sample_rgb, s=0.35, linewidths=0, rasterized=True)
        axis.set_xlim(lo[0], hi[0])
        axis.set_ylim(lo[1], hi[1])
        axis.set_zlim(lo[2], hi[2])
        axis.set_box_aspect(np.maximum(hi - lo, 1e-3))
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Z (m)")
        axis.set_zlabel("up (m)")
        axis.set_title(title)
        axis.view_init(elev=elev, azim=azim)
    fig.suptitle(
        f"{selected_name}: {points.shape[0]} points in the PLY ({draw_n} drawn). File axes: +X right, +Y down, +Z forward.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_pointcloud.png")
    plt.close(fig)

    fig, axes = plt.subplots(4, 3, figsize=(10, 11.2), dpi=130)
    titles = {
        "textured_success": "Textured, low error",
        "low_texture": "Low texture",
        "textured_high_error": "Repeating keys",
        "left_boundary": "Left search boundary",
    }
    for row, key in enumerate(("textured_success", "low_texture", "textured_high_error", "left_boundary")):
        box = crops[key]
        x, y, size = box["x"], box["y"], box["size"]
        sl = (slice(y, y + size), slice(x, x + size))
        axes[row, 0].imshow(left_rgb[sl])
        axes[row, 0].set_ylabel(titles[key], fontsize=9)
        err_a = np.ma.masked_invalid(np.abs(maps["SSD-5"][sl] - gt[sl]))
        err_b = np.ma.masked_invalid(np.abs(maps["SSD-11-LR"][sl] - gt[sl]))
        for axis, err in ((axes[row, 1], err_a), (axes[row, 2], err_b)):
            cmap = plt.cm.magma.copy()
            cmap.set_bad("#d9d9d9")
            axis.imshow(err, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])
    axes[0, 0].set_title("Left crop")
    axes[0, 1].set_title("|SSD-5 − GT| (px)")
    axes[0, 2].set_title("|SSD-11-LR − GT| (px)")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_failures.png", bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.2, 4.8), dpi=140)
    axis.imshow(left_rgb)
    colors_box = {
        "textured_success": "#1b9e77",
        "low_texture": "#d95f02",
        "textured_high_error": "#7570b3",
        "left_boundary": "#e7298a",
    }
    for key, color in colors_box.items():
        box = crops[key]
        rect = plt.Rectangle((box["x"], box["y"]), box["size"], box["size"], fill=False, edgecolor=color, linewidth=2)
        axis.add_patch(rect)
        axis.text(box["x"] + 4, box["y"] + 14, titles[key], color=color, fontsize=8, backgroundcolor="white")
    axis.axis("off")
    axis.set_title("Regions used in the failure figure")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_regions.png")
    plt.close(fig)


def write_summary(payload: dict) -> None:
    lines = [
        "Piano quarter-resolution stereo run",
        f"Image {payload['calibration']['width']} x {payload['calibration']['height']}",
        f"f = {payload['calibration']['f_px']:.3f} px",
        f"baseline = {payload['calibration']['baseline_mm']:.3f} mm",
        f"doffs = {payload['calibration']['doffs_px']:.3f} px",
        f"reference-valid pixels = {payload['evaluation_mask']['ref_pixels']}",
        f"reconstruction = {payload['selected_for_reconstruction']}",
        f"point count = {payload['point_count']}",
        "",
        f"{'config':16s} {'time_s':>8s} {'cov_%':>8s} {'MAE':>8s} {'>2px':>8s} {'>2+fail':>8s} {'Zmae_mm':>8s}",
    ]
    for row in payload["results"]:
        lines.append(
            f"{row['name']:16s} {row['runtime_s']:8.3f} {100 * row['coverage']:8.2f} "
            f"{row['mae_px']:8.3f} {100 * row['bad2']:8.2f} {100 * row['bad2_failaware']:8.2f} "
            f"{1000 * row['depth_mae_m']:8.1f}"
        )
    hand = payload["hand_calculation"]
    lines.extend(
        [
            "",
            f"Hand calc Z(d=24) = {hand['z_24_m']:.4f} m",
            f"Hand calc Z(d=12) = {hand['z_12_m']:.4f} m",
            f"Finite difference at 24 px = {hand['finite_diff_24_m']:.4f} m",
            f"Finite difference at 12 px = {hand['finite_diff_12_m']:.4f} m",
        ]
    )
    text = "\n".join(lines) + "\n"
    (RESULTS / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
