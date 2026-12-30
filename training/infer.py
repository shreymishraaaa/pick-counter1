"""Draw detections of a model on pictures or a video (quick visual check).

  python -m training.infer --weights models/bag_best.pt --source videos/x.mp4
"""
import argparse

from ultralytics import YOLO

from detection.detector import pick_device

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    for r in YOLO(a.weights).predict(a.source, conf=a.conf, imgsz=a.imgsz, device=pick_device(), save=True, stream=True):
        pass
    print("Saved to", r.save_dir)
