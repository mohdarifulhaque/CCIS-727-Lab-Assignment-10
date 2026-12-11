# Stereo disparity, depth, and a point cloud

A rectified stereo pipeline on the Middlebury 2014 **Piano** pair (official quarter resolution). It estimates disparity with a hand-written SSD/SAD block matcher and with OpenCV StereoBM and StereoSGBM, converts disparity to metric depth, writes a colored PLY cloud, and scores every setting against the published ground truth.

The scene is a real photograph. It is not a synthetic test.

## Setup

Python 3.13 was used. Pinned packages are in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
python run_pipeline.py
python make_report.py
python make_demo.py
```

`download_data.py` fetches the public Middlebury training archives, checks their SHA-256, and extracts only the Piano scene into `data/Piano/`:

| File | SHA-256 |
| --- | --- |
| MiddEval3-data-Q.zip | `a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09` |
| MiddEval3-GT0-Q.zip | `489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45` |

The Piano images are already in `data/Piano/`, so a later run skips the download. `run_pipeline.py` also runs a synthetic shift test (a 12 px copy must come back as disparity 12, and `Z = fB/d` must give 4 m and 8 m) before touching the photograph.

## What the run writes

| Path | Contents |
| --- | --- |
| `results/metrics.csv` | One row per matcher: runtime, coverage, MAE, median AE, error rates, depth MAE |
| `results/metrics.json` | The same numbers plus calibration, masks, crops, and parameters |
| `results/summary.txt` | The table printed at the end of the run |
| `results/fig_inputs.png` | Left and right views |
| `results/fig_disparity.png` | Ground truth, SSD-5, SSD-11 with a left-right check, and the selected map |
| `results/fig_depth_mask.png` | Depth in meters and the pixels that were not converted |
| `results/fig_pointcloud.png` | Two views of the cloud |
| `results/fig_failures.png` | Carpet, blank wall, keys, and the left border |
| `results/fig_regions.png` | Those four windows on the left view |
| `results/piano_cloud.ply` | Binary PLY, meters, left-camera frame |
| `results/disparity_selected.npy` | Selected disparity (NaN = rejected) |
| `results/depth_selected.npy` | Selected depth in meters |
| `report.pdf` | 3–5 page report. Numbers are read from `metrics.json` |
| `demo.mp4` | Narrated walkthrough of the run |

## Geometry

From `data/Piano/calib.txt`, unchanged (the 707×481 quarter-resolution images were not resized):

- `f = 713.189` px, principal point `(356.021, 238.263)` on the left camera
- `doffs = 31.340` px, which is `cx_right - cx_left`
- baseline `178.089` mm
- depth `Z = f * B / (d + doffs)` with `B` and `Z` in meters
- camera frame stored in the PLY: **+X right, +Y down, +Z forward**

Disparity search is `d = 0 … 63` for every method. `calib.txt` allows `0 … 64`; 64 levels is the multiple of 16 that OpenCV requires, and ground truth on this pair stays below 55 px. OpenCV's integer disparity is divided by 16 before any of the math above.

Pixels with a non-finite or non-positive disparity are not divided and are not written to the cloud.

## Evaluation mask

A pixel is reference-valid when `mask0nocc.png == 255` and `disp0GT.pfm` is finite and positive (non-occluded). Mask value 128 is occluded but still has ground truth and is reported separately. Mask value 0 has no ground truth. Coverage is the fraction of reference-valid pixels the matcher accepted. MAE uses accepted reference pixels only. The failure-aware error rate uses every reference-valid pixel and counts a rejection as an error.

## Dataset

D. Scharstein, H. Hirschmuller, Y. Kitajima, G. Krathwohl, N. Nesic, X. Wang, and P. Westling. High-resolution stereo datasets with subpixel-accurate ground truth. German Conference on Pattern Recognition (GCPR), 2014.

Middlebury grants permission to use and publish the images and disparity maps on https://vision.middlebury.edu/stereo/data/ and asks for that citation. StereoBM and StereoSGBM are from OpenCV. The semi-global matcher follows Hirschmuller, Stereo Processing by Semiglobal Matching and Mutual Information, IEEE TPAMI 2008. The SSD and SAD matchers in `stereo.py` were written for this assignment.

## Assistance

Coding and writing assistance came from the Cursor Grok agent. The dataset, the published depth formula, and the OpenCV matchers were not written here. This note is the disclosure the assignment asks for.
