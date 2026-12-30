"""Downloads the pretrained models and prepares the text prompts (one time)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.loader import load_settings, resolve

os.chdir(resolve("models"))
from ultralytics import YOLO

for w in ("yolo26n.pt", "yolo26s.pt", "yolo26n-pose.pt", "yoloe-26s-seg.pt"):
    YOLO(w)
    print("ok", w)
from detection.detector import Detector

cfg = load_settings({"detector": {"backend": "openvocab"}})
print("prompts ready on", Detector(cfg["detector"]).device)
