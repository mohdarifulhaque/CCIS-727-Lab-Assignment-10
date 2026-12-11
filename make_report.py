"""Build report.pdf from results/metrics.json so the prose cannot drift from the run."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from fpdf import FPDF
from PIL import Image

import stereo

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "report.pdf"


def load() -> dict:
    return json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))


def row_by_name(payload: dict, name: str) -> dict:
    for row in payload["results"]:
        if row["name"] == name:
            return row
    raise KeyError(name)


def pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def px(value: float) -> str:
    return f"{value:.2f} px"


def mm(value_m: float) -> str:
    return f"{1000 * value_m:.0f} mm"


class Report(FPDF):
    def footer(self) -> None:
        self.set_y(-0.42)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(80, 80, 80)
        self.cell(0, 0.25, f"Rectified stereo on Middlebury Piano  |  {self.page_no()} / {{nb}}", align="C")
        self.set_text_color(0, 0, 0)


def heading(pdf: Report, text: str) -> None:
    pdf.ln(0.08)
    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(0, 0.22, text, align="L")
    pdf.ln(0.02)
    pdf.set_font("Helvetica", size=10)


def body(pdf: Report, text: str) -> None:
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(0, 0.165, text, align="L")
    pdf.ln(0.035)


def caption(pdf: Report, text: str) -> None:
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(50, 50, 50)
    pdf.multi_cell(0, 0.14, text, align="L")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(0.06)


def place_image(pdf: Report, path: Path, max_h: float) -> None:
    usable = pdf.w - pdf.l_margin - pdf.r_margin
    with Image.open(path) as image:
        aspect = image.height / image.width
    height = usable * aspect
    width = usable
    if height > max_h:
        height = max_h
        width = height / aspect
    if pdf.get_y() + height > pdf.h - pdf.b_margin:
        pdf.add_page()
    x = pdf.l_margin + (usable - width) / 2
    pdf.image(str(path), x=x, y=pdf.get_y(), w=width, h=height)
    pdf.set_y(pdf.get_y() + height + 0.04)


def crop_selected(payload: dict, disparity: np.ndarray, gt: np.ndarray, ref_valid: np.ndarray, key: str) -> dict:
    box = payload["crops"][key]
    sl = (
        slice(box["y"], box["y"] + box["size"]),
        slice(box["x"], box["x"] + box["size"]),
    )
    region = ref_valid[sl]
    ok = region & np.isfinite(disparity[sl]) & (disparity[sl] > 0)
    err = np.abs(disparity[sl][ok] - gt[sl][ok])
    return {
        "mae": float(np.mean(err)),
        "medae": float(np.median(err)),
        "coverage": float(ok.sum() / region.sum()),
    }


def build() -> None:
    payload = load()
    calib = payload["calibration"]
    hand = payload["hand_calculation"]
    crops = payload["crops"]
    occ = payload["occlusion"]
    sens = payload["sensitivity"]
    by = lambda name: row_by_name(payload, name)

    gt = stereo.read_pfm(str(ROOT / "data" / "Piano" / "disp0GT.pfm"))
    nocc = cv2.imread(str(ROOT / "data" / "Piano" / "mask0nocc.png"), cv2.IMREAD_GRAYSCALE)
    ref_valid = stereo.reference_valid(gt, nocc)
    selected_disp = np.load(RESULTS / "disparity_selected.npy")
    depth = np.load(RESULTS / "depth_selected.npy")
    finite_depth = depth[np.isfinite(depth)]
    depth_lo, depth_hi = np.percentile(finite_depth, [1, 99])

    selected_crops = {key: crop_selected(payload, selected_disp, gt, ref_valid, key) for key in crops}

    pdf = Report(format="Letter", unit="in")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=0.55)
    pdf.set_margins(0.62, 0.52, 0.62)
    pdf.set_title("Stereo disparity, depth, and a point cloud")
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(0, 0.26, "Stereo disparity, metric depth, and a point cloud", align="L")
    pdf.set_font("Helvetica", size=10)
    pdf.ln(0.02)
    body(
        pdf,
        "This note turns one calibrated, rectified stereo pair into a disparity map, a depth map in meters, and a colored point cloud, and it records where those estimates hold up. The photograph is real. Nothing here is a synthetic scene presented as a real room.",
    )

    heading(pdf, "1. Data and geometry")
    body(
        pdf,
        "The pair is Piano from the Middlebury 2014 training set at the official quarter resolution (trainingQ). Middlebury allows the images and disparity maps to be used and published and asks for the GCPR 2014 citation below. The views are im0.png and im1.png, with calib.txt, disp0GT.pfm, and mask0nocc.png. They are "
        f"{calib['width']} by {calib['height']} pixels. That is already about 640 pixels wide, so the images were not resized and the published calibration was not scaled.",
    )
    body(
        pdf,
        f"The left camera has focal length f = {calib['f_px']:.3f} px and principal point ({calib['cx0']:.3f}, {calib['cy0']:.3f}). The right camera shares f and cy; its cx is {calib['cx1']:.3f}. doffs = cx1 - cx0 = {calib['doffs_px']:.3f} px. The baseline in calib.txt is {calib['baseline_mm']:.3f} mm, which is {calib['baseline_m']:.6f} m. That baseline is the published value, not an assumed one. Pixel (x, y) uses the same origin as cx and cy: the top-left pixel, x to the right and y down.",
    )
    body(
        pdf,
        "For this rectified pair the depth of a left-image pixel is Z = f B / (d + doffs), with B and Z in meters. Adding doffs accounts for the principal-point offset. Back-projection uses only the left intrinsics: X = (x - cx) Z / f and Y = (y - cy) Z / f. The PLY file stores that camera frame, +X right, +Y down, +Z forward, in meters. The plots flip the sign of Y so that up is up, and the axes are labeled in meters.",
    )
    body(
        pdf,
        f"calib.txt reports a residual vertical disparity of {calib['dyavg_px']:.3f} px on average and {calib['dymax_px']:.3f} px at worst, so a horizontal search is reasonable and rectification is not perfect. The file allows disparities 0 through {calib['ndisp'] - 1}. Every matcher searches 0 through {calib['search_dmax_inclusive']}, because OpenCV needs a count that is a multiple of 16 and the ground-truth values used only for the color scale run from {calib['vmin_display_only']:.0f} to {calib['vmax_display_only']:.0f}. Those display limits are not given to the matchers.",
    )
    n_ref = payload["evaluation_mask"]["ref_pixels"]
    body(
        pdf,
        f"A pixel is reference-valid when mask0nocc equals 255 and the ground-truth disparity is finite and positive. That is the non-occluded set: {n_ref:,} pixels, {pct(payload['evaluation_mask']['image_fraction'])} of the image. Mask value 128 ({occ['mask_128_occluded_with_gt']:,} pixels) is occluded but still has ground truth and is scored on its own, not inside the reference set. Mask value 0 ({occ['mask_0_no_gt']:,} pixels) has no ground truth. A matcher accepts a pixel when its disparity is finite and strictly positive; left-right configurations also require the two views to agree within 1 px. Coverage is the accepted share of the reference set. MAE and the plain \"error > 2 px\" rate use accepted reference pixels only. The failure-aware rate uses every reference pixel and counts a rejection as an error, so dropped pixels are not silent.",
    )
    place_image(pdf, RESULTS / "fig_inputs.png", max_h=1.95)
    caption(pdf, "Figure 1. Left (reference) and right views of Piano, 707 x 481.")

    heading(pdf, "2. Correspondence")
    body(
        pdf,
        "SSD and SAD are implemented in stereo.py. At a left pixel x, disparity d compares the grayscale window with the right image at x - d. The cost is the sum of squared or absolute differences, and the whole window has to sit in the overlap or the cost is discarded. The winner is the minimum over d = 0 ... 63. A parabola on the costs at d - 1, d, and d + 1 is the subpixel variant. The left-right check keeps the pixel only when the right image's own disparity agrees within 1 px.",
    )
    body(
        pdf,
        "StereoBM and StereoSGBM are the library comparison. OpenCV returns a 16-bit fixed-point disparity, so the value is divided by 16 before any metric or depth is computed. Both use 64 disparities, uniqueness ratio 10, speckle window 100, speckle range 2, and a left-right cap of 1 px. StereoBM also applies an X-Sobel prefilter of size 9 with cap 31 and a texture threshold of 10. SGBM uses P1 = 8 w^2, P2 = 32 w^2, and the five-direction mode. Every method sees the same OpenCV grayscale image. SGBM follows Hirschmuller's semi-global matcher (TPAMI 2008); the block matchers above are the baseline it is compared with.",
    )
    ssd5, ssd11 = by("SSD-5"), by("SSD-11")
    ssd11lr, sad11 = by("SSD-11-LR"), by("SAD-11")
    sub = by("SSD-11-LR-sub")
    low5 = payload["breakdown"]["SSD-5"]["low_texture"]
    low11 = payload["breakdown"]["SSD-11"]["low_texture"]
    lowsg = payload["breakdown"]["SGBM-5"]["low_texture"]
    body(
        pdf,
        f"A larger window is the better of the two plain costs. SSD-11 has MAE {px(ssd11['mae_px'])} and median absolute error {px(ssd11['medae_px'])} at {pct(ssd11['coverage'])} coverage. SSD-5 has MAE {px(ssd5['mae_px'])} and median {px(ssd5['medae_px'])} at {pct(ssd5['coverage'])}. The mean is much larger than the median because a minority of pixels are off by many pixels: the typical SSD-11 pixel is about half a pixel from the truth, while the mean is pulled up by the failures below. On low-texture reference pixels (Sobel magnitude at or below the 20th percentile, threshold {payload['texture']['threshold']:.2f}) the window size shows up more clearly: MAE {px(low11['mae_px'])} at window 11 versus {px(low5['mae_px'])} at window 5. SAD-11 is slightly worse than SSD-11 ({px(sad11['mae_px'])} versus {px(ssd11['mae_px'])}). The two views were exposed together, so large intensity outliers are uncommon and the squared cost stays a bit sharper.",
    )
    occ11 = occ["SSD-11_on_occluded"]
    occ11lr = occ["SSD-11-LR_on_occluded"]
    occsg = occ["SGBM-5_on_occluded"]
    body(
        pdf,
        f"The left-right check trades coverage for cleaner accepted pixels. SSD-11-LR lowers MAE from {px(ssd11['mae_px'])} to {px(ssd11lr['mae_px'])}, but coverage falls from {pct(ssd11['coverage'])} to {pct(ssd11lr['coverage'])} and the failure-aware share of errors above 2 px rises from {pct(ssd11['bad2_failaware'])} to {pct(ssd11lr['bad2_failaware'])}. The pixels it keeps are better. Counting the pixels it drops as failures, the net rate is not better. On occlusions the check earns its cost. Of the {occ['mask_128_occluded_with_gt']:,} occluded pixels that still have ground truth, SSD-11 labels {pct(occ11['accepted_fraction'])} and is off by {px(occ11['mae_px'])}. SSD-11-LR labels {pct(occ11lr['accepted_fraction'])} of them. SGBM-5 labels {pct(occsg['accepted_fraction'])} and is still off by {px(occsg['mae_px'])} on the ones it keeps. There is no second view of an occluded point, so a consistency check should reject them, and the ones that leak through remain much worse than the non-occluded error.",
    )

    carpet, wall = crops["textured_success"], crops["low_texture"]
    keys, blinds = crops["textured_high_error"], crops["left_boundary"]
    sc = selected_crops
    body(
        pdf,
        "Figure 2 marks four 110-pixel windows. Figure 6 shows the same windows as close-ups of absolute error (gray means the matcher rejected the pixel).",
    )
    body(
        pdf,
        f"The carpet at ({carpet['x']}, {carpet['y']}) is the success. It is textured and it does not repeat. SSD-5 already has MAE {px(carpet['SSD-5']['mae_px'])} at {pct(carpet['SSD-5']['coverage'], 0)} coverage, and SGBM-5 reaches {px(sc['textured_success']['mae'])}. The blank ceiling at ({wall['x']}, {wall['y']}) is the texture failure. There is almost no gradient, so many disparities have nearly the same cost. SSD-5 has MAE {px(wall['SSD-5']['mae_px'])} while still accepting {pct(wall['SSD-5']['coverage'])} of the window: it is confidently wrong. SSD-11 with a left-right check is still at {px(wall['SSD-11-LR']['mae_px'])}. SGBM-5 only gets the window down to {px(sc['low_texture']['mae'])}, and the median error there is {px(sc['low_texture']['medae'])}, so the mistake is a bias across the patch rather than a few bad pixels.",
    )
    body(
        pdf,
        f"The keys at ({keys['x']}, {keys['y']}) are the repetition case, and they are only a partial failure. White keys repeat, but the black keys break the period. SSD-5 has MAE {px(keys['SSD-5']['mae_px'])} here, against {px(carpet['SSD-5']['mae_px'])} on the carpet, and the close-up puts the remaining error on the key edges. SSD-11-LR brings the same window to {px(keys['SSD-11-LR']['mae_px'])}, and SGBM-5 to {px(sc['textured_high_error']['mae'])}. The blinds at ({blinds['x']}, {blinds['y']}) are the repetition case that actually collapses, and they sit on the search boundary. The slats match many horizontal shifts, and a pixel with column x < d has no partner in the right image. SSD-5 has MAE {px(blinds['SSD-5']['mae_px'])} at {pct(blinds['SSD-5']['coverage'])} coverage. SSD-11-LR still has MAE {px(blinds['SSD-11-LR']['mae_px'])} and keeps only {pct(blinds['SSD-11-LR']['coverage'])}. SGBM-5 keeps {pct(sc['left_boundary']['coverage'])} and the kept pixels have MAE {px(sc['left_boundary']['mae'])}, so most of the repair is rejection of the border rather than a correct match on every slat.",
    )
    place_image(pdf, RESULTS / "fig_regions.png", max_h=2.55)
    caption(pdf, "Figure 2. Windows discussed above: carpet (success), ceiling (no texture), keys (repeated, but anchored by the black keys), and the left border with the blinds.")

    heading(pdf, "3. Depth and reconstruction")
    sgbm = by("SGBM-5")
    body(
        pdf,
        f"Depth is computed only where disparity is finite and strictly positive. Zero, negative, rejected, and out-of-support pixels are left undefined and are not divided. The map and the cloud use SGBM-5. It was selected because it has the lowest failure-aware error at 0.5 px ({pct(sgbm['bad05_failaware'])}), then the lowest MAE. Half a pixel is the full-resolution Middlebury \"bad 2.0\" threshold scaled by the quarter-resolution factor of 4. The assignment's own test, error above 2 px, is also reported. On these 707-pixel images, 2 px corresponds to 8 px at full resolution, so it is a loose test and was not used to choose the map.",
    )
    body(
        pdf,
        f"SGBM-5 accepts {pct(sgbm['coverage'])} of the non-occluded pixels. Disparity MAE is {px(sgbm['mae_px'])}, the median absolute error is {px(sgbm['medae_px'])}, and {pct(sgbm['bad2'])} of the accepted pixels exceed 2 px. Counting rejections, {pct(sgbm['bad2_failaware'])} of reference pixels are either rejected or off by more than 2 px. Depth MAE on the accepted reference pixels is {mm(sgbm['depth_mae_m'])}. The cloud has {payload['point_count']:,} points. It contains every pixel the matcher accepted, including some occluded pixels and some pixels with no ground truth, because those decisions do not look at the ground-truth mask. Displayed depth colors use the 1st to 99th percentile, {depth_lo:.2f} m to {depth_hi:.2f} m. The file is not clipped: valid depths run from {finite_depth.min():.2f} m to {finite_depth.max():.2f} m.",
    )
    place_image(pdf, RESULTS / "fig_disparity.png", max_h=2.85)
    caption(pdf, "Figure 3. Disparity in pixels, shared scale 0 to 55. Gray pixels were rejected or lie outside the search support. SGBM-5 is the map that was converted to depth.")
    place_image(pdf, RESULTS / "fig_depth_mask.png", max_h=2.05)
    caption(pdf, "Figure 4. Left: depth in meters from SGBM-5. Right: pixels that were not converted (red), including the unsupported left border and patches the matcher rejected.")
    place_image(pdf, RESULTS / "fig_pointcloud.png", max_h=2.25)
    caption(
        pdf,
        f"Figure 5. Two views of the cloud ({payload['point_count']:,} points stored, 80,000 drawn). Axes are meters. The plot shows X to the right, Z forward, and up. The PLY itself stores camera Y pointing down.",
    )

    heading(pdf, "4. Quantitative evaluation")
    body(
        pdf,
        "Every row uses the non-occluded mask from Section 1. \" >2 px\" is the share of accepted reference pixels whose absolute disparity error exceeds 2 px. \" >2 px + fail\" counts a reference pixel that was rejected as an error as well. Depth MAE is in millimeters on accepted reference pixels with a positive denominator d + doffs. Times are one wall-clock pass on Apple Silicon (arm64), Python "
        f"{payload['versions']['python']}, OpenCV {payload['versions']['opencv']}, {payload['opencv_threads']} OpenCV threads. A second run moves the times by a few milliseconds; the accuracy columns do not move. Left-right rows include the right-image search. The subpixel row does not search again; it fits a parabola on the SSD-11 costs.",
    )

    table_height = 0.2 * (1 + len(payload["results"])) + 0.35
    if pdf.get_y() + table_height > pdf.h - pdf.b_margin:
        pdf.add_page()

    headers = ["Config", "Time s", "Cov.", "MAE px", "Med. px", ">2 px", ">2+fail", "Z mm"]
    widths = [1.28, 0.62, 0.62, 0.68, 0.68, 0.68, 0.78, 0.58]
    row_h = 0.2
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_fill_color(226, 226, 226)
    for header, width in zip(headers, widths):
        pdf.cell(width, row_h, header, border=1, align="C", fill=True)
    pdf.ln(row_h)
    pdf.set_font("Helvetica", size=7.5)
    for index, row in enumerate(payload["results"]):
        label = row["name"]
        if label == payload["selected_for_reconstruction"]:
            label = label + " *"
        values = [
            label,
            f"{row['runtime_s']:.3f}",
            f"{100 * row['coverage']:.1f}%",
            f"{row['mae_px']:.2f}",
            f"{row['medae_px']:.2f}",
            f"{100 * row['bad2']:.1f}%",
            f"{100 * row['bad2_failaware']:.1f}%",
            f"{1000 * row['depth_mae_m']:.0f}",
        ]
        pdf.set_fill_color(232, 240, 232) if row["name"] == payload["selected_for_reconstruction"] else pdf.set_fill_color(255, 255, 255)
        if index % 2 == 1 and row["name"] != payload["selected_for_reconstruction"]:
            pdf.set_fill_color(245, 245, 245)
        for value, width in zip(values, widths):
            pdf.cell(width, row_h, value, border=1, align="C", fill=True)
        pdf.ln(row_h)
    pdf.ln(0.05)
    caption(pdf, "Table 1. * is the reconstruction (SGBM-5). Green row is that same setting. Med. is the median absolute disparity error.")

    bm5, bm11 = by("BM-5"), by("BM-11")
    body(
        pdf,
        f"StereoBM-5 is why coverage has to sit next to MAE. Its MAE is {px(bm5['mae_px'])} and only {pct(bm5['bad2'])} of the pixels it keeps exceed 2 px, but it keeps {pct(bm5['coverage'])} of the reference. The failure-aware rate is {pct(bm5['bad2_failaware'])}, worse than plain SSD-11 at {pct(ssd11['bad2_failaware'])}. The texture threshold is throwing away the hard half of the scene. BM-11 keeps {pct(bm11['coverage'])}, MAE rises to {px(bm11['mae_px'])}, and the failure-aware rate falls to {pct(bm11['bad2_failaware'])}. SGBM-5 is the best balance in the table: failure-aware error above 2 px is {pct(sgbm['bad2_failaware'])}, and above 0.5 px it is {pct(sgbm['bad05_failaware'])}.",
    )
    near, far = sens["near_p90"], sens["far_p10"]
    body(
        pdf,
        f"Hand calculation, with f = 800 px, B = 0.12 m, and no principal-point offset. Z(24) = 800 x 0.12 / 24 = {hand['z_24_m']:.0f} m. Z(12) = 800 x 0.12 / 12 = {hand['z_12_m']:.0f} m. One extra pixel of disparity changes the depth by Z(24) - Z(25) = 4 - 3.84 = {hand['finite_diff_24_m']:.2f} m, and by Z(12) - Z(13) = 8 - 96/13 = {hand['finite_diff_12_m']:.3f} m. The derivative dZ/dd = -f B / d^2 is {hand['derivative_24_m']:.3f} m and {hand['derivative_12_m']:.3f} m at those two disparities. Since Z = f B / d, a one-pixel mistake grows like Z squared: the absolute depth error is about Z^2 |dd| / (f B). Doubling the distance multiplies that error by four, which is why a distant background is where stereo falls apart even when the matcher is only slightly wrong.",
    )
    body(
        pdf,
        f"On Piano the same derivative includes doffs. At the near 90th percentile of non-occluded disparity (d = {near['disparity_px']:.2f} px) the depth is {near['z_m']:.2f} m and one pixel is {100 * near['one_px_dz_m']:.1f} cm. At the far 10th percentile (d = {far['disparity_px']:.2f} px) the depth is {far['z_m']:.2f} m and one pixel is {100 * far['one_px_dz_m']:.1f} cm. This room is not deep enough for the fourfold jump in the textbook pair, but the far end is already about twice as sensitive as the near end. The subpixel fit is aimed at exactly this term: it does not fix the ceiling, and the failure-aware 2 px rate barely moves ({pct(ssd11lr['bad2_failaware'])} to {pct(sub['bad2_failaware'])}), but the median absolute error of SSD-11-LR falls from {px(ssd11lr['medae_px'])} to {px(sub['medae_px'])}.",
    )

    heading(pdf, "5. Demonstration and reflection")
    body(
        pdf,
        f"The carpet is the region that works. Texture is local and not periodic, SSD-5 is already at {px(carpet['SSD-5']['mae_px'])}, and SGBM-5 is at {px(sc['textured_success']['mae'])}. The ceiling is the region that fails. SSD-5 is off by {px(wall['SSD-5']['mae_px'])} across a surface that should be smooth, and SGBM-5 is still off by {px(sc['low_texture']['mae'])} with a similar median, so the wrong disparity is consistent inside the patch. A 5-pixel smoothness neighborhood never reaches the book or the lamp, which are the nearest textured cues.",
    )
    body(
        pdf,
        f"The change that the table already supports is to stop scoring each pixel alone wherever any texture remains. On the whole low-texture class, not just this one window, MAE falls from {px(low5['mae_px'])} (SSD-5) to {px(low11['mae_px'])} (SSD-11) to {px(lowsg['mae_px'])} (SGBM-5), and the failure-aware 2 px rate falls from {pct(ssd11['bad2_failaware'])} to {pct(sgbm['bad2_failaware'])}. The ceiling shows the limit of that idea: once a large region shares one bad minimum, smoothing preserves it. The justified next step is a match cost that does not use raw intensity (a gradient or a census bitstring) so a flat wall does not prefer an arbitrary brightness match, together with a smoothness reach long enough to touch a textured boundary. The parabola is worth keeping, because Section 4 shows that the leftover half-pixel is already several centimeters of depth, but it is not the fix for the ceiling.",
    )
    body(
        pdf,
        "This is passive stereo. It assumes a static scene, a rectified pair, surfaces that look the same in both cameras, and a distinctive match on the horizontal epipolar line. The ceiling and the blinds break that last assumption. Structured light, which is how Middlebury measured this ground truth, projects a known pattern, so a blank wall still has correspondences. That drops the texture assumption and adds others: the projector must be calibrated, ambient light cannot wash the code out, and a specular surface such as the lamp base can hide the pattern. Photometric stereo does not match two cameras. One camera stays fixed and the lighting changes, and the output is a field of normals. It can recover a textureless surface if the reflectance is Lambertian and the lights are known, but integrating normals into depth has its own scale ambiguity and does not use Z = f B / d. Its failures are shadows and highlights, not occlusion and repeated texture.",
    )
    place_image(pdf, RESULTS / "fig_failures.png", max_h=3.55)
    caption(pdf, "Figure 6. Rows, top to bottom: carpet, ceiling, keys, blinds. Columns: left crop, |SSD-5 - GT|, |SSD-11-LR - GT|, scaled 0 to 5 px. Gray means rejected.")

    heading(pdf, "6. Reproducibility")
    body(
        pdf,
        "From the project directory, create the virtual environment, install requirements.txt, then run download_data.py, run_pipeline.py, make_report.py, and make_demo.py. download_data.py checks the SHA-256 of the two Middlebury quarter-resolution archives and extracts Piano. The hashes are recorded in the README. This PDF is generated from results/metrics.json, results/disparity_selected.npy, and the figures that same run wrote. The cloud is results/piano_cloud.ply. The narrated walkthrough is demo.mp4.",
    )
    body(
        pdf,
        "Dataset: D. Scharstein, H. Hirschmuller, Y. Kitajima, G. Krathwohl, N. Nesic, X. Wang, and P. Westling, High-resolution stereo datasets with subpixel-accurate ground truth, GCPR 2014. Matcher: H. Hirschmuller, Stereo processing by semiglobal matching and mutual information, IEEE TPAMI 2008, as implemented by OpenCV. The SSD and SAD code was written for this assignment. Coding and writing assistance came from the Cursor Grok agent; the dataset, the depth formula, and the OpenCV matchers did not.",
    )

    pdf.output(str(OUT))
    print(f"Wrote {OUT} ({pdf.pages_count} pages)")


if __name__ == "__main__":
    build()
