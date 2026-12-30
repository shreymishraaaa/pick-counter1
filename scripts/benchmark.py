"""Measure real speed on this computer: model x resolution x device.

  python scripts/benchmark.py videos/samples/mixkit_47237.mp4

Times the complete engine (detect + track + count) on real frames. Close other
heavy programs first. Speed says nothing about accuracy.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np

from config.loader import load_settings
from counting.engine import Engine
from detection.detector import Detector

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--frames", type=int, default=60)
ap.add_argument("--sizes", default="480,640,960,1280")
a = ap.parse_args()
cap, frames = cv2.VideoCapture(a.video), []
while len(frames) < a.frames and (r := cap.read())[0]:
    frames.append(r[1])
h, w = frames[0].shape[:2]
line = {"type": "line", "line": [[.5, 0], [.5, 1]]}
print(f"{'model':28}{'device':8}{'imgsz':>6}{'median ms':>11}{'p95 ms':>8}{'FPS':>7}")
runs = [("coco", "models/yolo26n.pt", "mps"), ("coco", "models/yolo26s.pt", "mps"),
        ("openvocab", "models/yoloe-26s-seg.pt", "mps"), ("coco", "models/yolo26n.pt", "cpu")]
for backend, weights, dev in runs:
    cfg = load_settings({"detector": {"backend": backend, f"{backend}_weights": weights, "device": dev}})
    det = Detector(cfg["detector"])
    for size in map(int, a.sizes.split(",")):
        det.cfg["imgsz"] = size
        eng, ms = Engine(cfg, line, (w, h), 25, det), []
        for f in frames[:5]:
            det(f)                            # warm-up is not timed
        for i, f in enumerate(frames):
            t = time.perf_counter(); eng.process(f, i, i / 25); ms.append((time.perf_counter() - t) * 1000)
        m = float(np.median(ms))
        print(f"{Path(weights).name:28}{dev:8}{size:6}{m:11.1f}{np.percentile(ms, 95):8.1f}{1000 / m:7.1f}", flush=True)
