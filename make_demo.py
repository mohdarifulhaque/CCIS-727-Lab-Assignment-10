"""Build a narrated 2-3 minute walkthrough from the saved figures and metrics."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FRAMES = RESULTS / "demo_frames"
AUDIO = RESULTS / "demo_audio"
OUT = ROOT / "demo.mp4"

W, H = 1280, 720
BG = (248, 246, 242)
INK = (24, 28, 32)
BAR = (28, 54, 82)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def mono(size: int) -> ImageFont.FreeTypeFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Courier.ttc",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return font(size)


def fit_image(slide: Image.Image, path: Path, box: tuple[int, int, int, int]) -> None:
    image = Image.open(path).convert("RGB")
    x0, y0, x1, y1 = box
    max_w, max_h = x1 - x0, y1 - y0
    scale = min(max_w / image.width, max_h / image.height)
    resized = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.Resampling.LANCZOS)
    x = x0 + (max_w - resized.width) // 2
    y = y0 + (max_h - resized.height) // 2
    slide.paste(resized, (x, y))


def new_slide(title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    slide = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(slide)
    draw.rectangle((0, 0, W, 64), fill=BAR)
    draw.text((36, 16), title, font=font(28, bold=True), fill=(255, 255, 255))
    return slide, draw


def synthesize(text: str, path: Path) -> None:
    attempts = [
        ["say", "-v", "Samantha", "-r", "168", "-o", str(path), text],
        ["say", "-v", "Alex", "-r", "168", "-o", str(path), text],
        ["say", "-r", "168", "-o", str(path), text],
    ]
    last = None
    for command in attempts:
        last = subprocess.run(command, capture_output=True, text=True)
        if last.returncode == 0 and path.is_file() and path.stat().st_size > 1000:
            return
    raise RuntimeError(f"say failed: {last.stderr if last else 'no output'}")


def encode(png: Path, audio: Path, mp4: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-framerate",
            "25",
            "-i",
            str(png),
            "-i",
            str(audio),
            "-c:v",
            "libx264",
            "-tune",
            "stillimage",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-pix_fmt",
            "yuv420p",
            "-shortest",
            str(mp4),
        ],
        check=True,
        capture_output=True,
    )


def main() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("say") is None:
        raise RuntimeError("ffmpeg and say are required to build the demo.")
    payload = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    crops = payload["crops"]
    sgbm = next(row for row in payload["results"] if row["name"] == "SGBM-5")
    bm5 = next(row for row in payload["results"] if row["name"] == "BM-5")
    low5 = payload["breakdown"]["SSD-5"]["low_texture"]["mae_px"]
    lowsg = payload["breakdown"]["SGBM-5"]["low_texture"]["mae_px"]
    wall = crops["low_texture"]["SSD-5"]["mae_px"]
    carpet = crops["textured_success"]["SSD-5"]["mae_px"]

    slides = [
        (
            "The run",
            (RESULTS / "summary.txt").read_text(encoding="utf-8"),
            "log",
            "This is the stereo pipeline on the Middlebury Piano pair. "
            "The command is python run_pipeline.py. "
            "It matches the real 707 by 481 photographs and prints this table: "
            "runtime, coverage, disparity error, and depth error for every setting.",
        ),
        (
            "Calibration",
            RESULTS / "fig_inputs.png",
            "image",
            "Calibration is taken from calib.txt, not guessed. "
            "Focal length is 713 pixels. Baseline is 178 millimeters. "
            "Depth equals focal length times baseline, divided by disparity plus doffs. "
            "Doffs is 31.3 pixels, the offset between the principal points. "
            "The cloud is in meters: X right, Y down, Z forward.",
        ),
        (
            "Disparity",
            RESULTS / "fig_disparity.png",
            "image",
            "Disparity is shown from 0 to 55 pixels. Gray means the matcher refused that pixel. "
            "Sum of squared differences with a five-pixel window follows the piano, but it is noisy. "
            "An eleven-pixel window plus a left-right check is cleaner and leaves holes. "
            "SGBM, semi-global matching with a five-pixel block, is the map converted to depth.",
        ),
        (
            "Where it works, and where it does not",
            RESULTS / "fig_regions.png",
            "image",
            f"The carpet works. It is textured and not repeated, and the five-pixel matcher is already within {carpet:.1f} pixels. "
            f"The blank ceiling fails. Nothing there is unique, and that matcher is off by {wall:.1f} pixels while still accepting the patch. "
            "The blinds fail twice over: the slats repeat, and the left border has no partner in the right image.",
        ),
        (
            "Depth and the point cloud",
            RESULTS / "fig_pointcloud.png",
            "image",
            f"Non-positive and rejected disparities are masked before the division. "
            f"The cloud holds {payload['point_count']:,} colored points. "
            "One view shows the piano and the lamp. The other shows them sitting in front of the back wall. "
            "Stored axes are X right, Y down, and Z forward, in meters.",
        ),
        (
            "Error, coverage, and one pixel of depth",
            RESULTS / "fig_depth_mask.png",
            "image",
            f"SGBM-5 keeps {100 * sgbm['coverage']:.0f} percent of the non-occluded pixels, "
            f"with disparity error {sgbm['mae_px']:.2f} pixels and depth error {1000 * sgbm['depth_mae_m']:.0f} millimeters. "
            f"Block matching's mean error is only {bm5['mae_px']:.2f} pixels, but it keeps {100 * bm5['coverage']:.0f} percent of the pixels, so counting the misses it is worse. "
            "With focal length 800 and baseline 0.12 meters, disparity 24 is 4 meters and disparity 12 is 8 meters. "
            "One extra pixel is 16 centimeters at 4 meters, and 62 centimeters at 8 meters.",
        ),
        (
            "What to change, and what this is not",
            RESULTS / "fig_failures.png",
            "image",
            f"Where some texture remains, smoothing helps: low-texture error falls from {low5:.1f} pixels to {lowsg:.1f}. "
            "The ceiling is still biased, because the whole patch shares one wrong match. "
            "The next step is a census or gradient cost that can borrow disparity from a textured edge. "
            "Structured light would project a pattern onto that wall, which is how this ground truth was made. "
            "Photometric stereo would estimate normals from changing light instead of triangulating.",
        ),
    ]

    FRAMES.mkdir(parents=True, exist_ok=True)
    AUDIO.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    total_words = 0
    for index, (title, visual, kind, narration) in enumerate(slides, start=1):
        slide, draw = new_slide(title)
        if kind == "log":
            face = mono(18)
            y = 84
            for line in visual.splitlines():
                draw.text((48, y), line, font=face, fill=INK)
                y += 22
                if y > H - 36:
                    break
        else:
            fit_image(slide, visual, (36, 80, W - 36, H - 20))
        png = FRAMES / f"slide_{index:02d}.png"
        slide.save(png)
        aiff = AUDIO / f"slide_{index:02d}.aiff"
        synthesize(narration, aiff)
        mp4 = AUDIO / f"slide_{index:02d}.mp4"
        encode(png, aiff, mp4)
        clips.append(mp4)
        total_words += len(narration.split())
        print(f"slide {index}: {len(narration.split())} words")

    listing = AUDIO / "concat.txt"
    listing.write_text("".join(f"file '{clip}'\n" for clip in clips), encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(OUT)],
        check=True,
        capture_output=True,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(OUT)],
        check=True,
        capture_output=True,
        text=True,
    )
    duration = float(probe.stdout.strip())
    print(f"Wrote {OUT} ({duration:.1f} s, {total_words} words)")
    if not 120 <= duration <= 185:
        print("WARNING: demo duration is outside 2-3 minutes.")


if __name__ == "__main__":
    main()
