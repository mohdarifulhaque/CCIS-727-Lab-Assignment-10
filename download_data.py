"""Download the Middlebury 2014 Piano pair at official quarter resolution.

The archives are the public training release used by the Middlebury Stereo
Evaluation v3. Only the Piano scene is kept. Published images may be reused
if the GCPR 2014 paper is cited (see README).
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PIANO = DATA / "Piano"

ARCHIVES = (
    {
        "name": "MiddEval3-data-Q.zip",
        "url": "https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip",
        "sha256": "a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09",
        "members": (
            "MiddEval3/trainingQ/Piano/im0.png",
            "MiddEval3/trainingQ/Piano/im1.png",
            "MiddEval3/trainingQ/Piano/calib.txt",
        ),
    },
    {
        "name": "MiddEval3-GT0-Q.zip",
        "url": "https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-Q.zip",
        "sha256": "489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45",
        "members": (
            "MiddEval3/trainingQ/Piano/disp0GT.pfm",
            "MiddEval3/trainingQ/Piano/mask0nocc.png",
        ),
    },
)

REQUIRED = (
    "im0.png",
    "im1.png",
    "calib.txt",
    "disp0GT.pfm",
    "mask0nocc.png",
)


def piano_ready() -> bool:
    return all((PIANO / name).is_file() for name in REQUIRED)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out)
    tmp.replace(dest)


def ensure_piano() -> Path:
    if piano_ready():
        print(f"Piano pair already present at {PIANO}")
        return PIANO

    DATA.mkdir(parents=True, exist_ok=True)
    PIANO.mkdir(parents=True, exist_ok=True)
    for spec in ARCHIVES:
        dest = DATA / spec["name"]
        if not dest.is_file() or _sha256(dest) != spec["sha256"]:
            print(f"Downloading {spec['url']}")
            _download(spec["url"], dest)
        digest = _sha256(dest)
        if digest != spec["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {dest.name}: {digest}")
        print(f"Verified {dest.name}")
        with zipfile.ZipFile(dest) as archive:
            for member in spec["members"]:
                target = PIANO / Path(member).name
                with archive.open(member) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
                print(f"  extracted {target.name}")
        dest.unlink()

    if not piano_ready():
        raise RuntimeError("Piano extraction did not produce every required file.")
    return PIANO


if __name__ == "__main__":
    ensure_piano()
