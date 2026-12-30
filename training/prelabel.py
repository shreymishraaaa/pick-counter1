"""Step 2 (optional). Draft labels with the text-prompt model.

  python -m training.prelabel

These are GUESSES to save clicking time. Every picture must be corrected by a
person in CVAT/Roboflow; training on uncorrected guesses only copies mistakes.
"""
import argparse
from pathlib import Path

import cv2

from config.loader import load_settings
from detection.detector import Detector

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("datasets/raw"))
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    det = Detector(load_settings({"detector": {"backend": "openvocab"}})["detector"])
    out = a.raw / "labels_draft"
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted((a.raw / "images").glob("*.jpg")):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        d = det(img)
        lines = [f"{c} {(b[0]+b[2])/2/w:.6f} {(b[1]+b[3])/2/h:.6f} {(b[2]-b[0])/w:.6f} {(b[3]-b[1])/h:.6f}"
                 for b, s, c in zip(d.boxes, d.conf, d.cls) if s >= a.conf]
        (out / f"{p.stem}.txt").write_text("\n".join(lines))
    print("Drafts written to", out, "- review every picture before training")
