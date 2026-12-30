"""Step 1. Pull still pictures out of videos so they can be labelled.

  python -m training.extract_frames videos/my_clips --every 1.0

Near-identical and very blurry pictures are skipped. Files are named
<video>__<frame>.jpg: the part before "__" is used later to keep all pictures
of one video in the same split.
"""
import argparse
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np

EXT = {".mp4", ".mov", ".avi", ".webm", ".mkv"}


def group_name(path: Path) -> str:
    # The short hash keeps two different files called "cam1.mp4" apart.
    return re.sub(r"[^\w-]+", "-", path.stem) + "-" + hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:6]


def extract(video: Path, out: Path, every: float, min_change: float, min_sharp: float) -> int:
    cap = cv2.VideoCapture(str(video))
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 25) * every))
    last, i, saved = None, 0, 0
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                small = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
                changed = last is None or np.abs(small.astype(int) - last).mean() >= min_change
                if changed and cv2.Laplacian(small, cv2.CV_64F).var() >= min_sharp:
                    cv2.imwrite(str(out / f"{group_name(video)}__{i:07d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    last, saved = small.astype(int), saved + 1
        i += 1
    cap.release()
    return saved


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path, help="a video or a folder of videos")
    ap.add_argument("--out", type=Path, default=Path("datasets/raw/images"))
    ap.add_argument("--every", type=float, default=1.0, help="seconds between pictures")
    ap.add_argument("--min-change", type=float, default=2.0)
    ap.add_argument("--min-sharp", type=float, default=20.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    files = [a.source] if a.source.is_file() else sorted(p for p in a.source.rglob("*") if p.suffix.lower() in EXT)
    if not files:
        raise SystemExit("No videos found")
    for v in files:
        print(v.name, extract(v, a.out, a.every, a.min_change, a.min_sharp), "pictures")
