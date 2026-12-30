"""Step 4. Train YOLO26 on your labelled bags.

  python -m training.train --model yolo26n.pt --epochs 100
  python -m training.train --resume runs/bags/<name>/weights/last.pt

Works on Apple MPS, NVIDIA (Colab) and CPU. If the Mac runs out of memory,
lower --batch first, then --imgsz.
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from ultralytics import YOLO

from config.loader import ROOT
from detection.detector import pick_device

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/bags/data.yaml")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default=time.strftime("bags_%Y%m%d_%H%M%S"))
    ap.add_argument("--resume", help="path to last.pt of an interrupted run")
    a = ap.parse_args()
    if a.resume:
        YOLO(a.resume).train(resume=True)
    else:
        if not Path(a.data).exists():
            raise SystemExit(f"{a.data} not found. Label pictures and run training.split_dataset first.")
        local = ROOT / "models" / a.model
        m = YOLO(str(local if local.exists() else a.model))
        # A checkpoint is saved every 10 epochs, plus best.pt and last.pt.
        m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, patience=a.patience,
                device=pick_device(a.device), project=str(ROOT / "runs" / "bags"), name=a.name, save_period=10,
                hsv_v=0.5, degrees=5, scale=0.5, close_mosaic=10, seed=0)
        print(f"Next: python -m training.validate --weights runs/bags/{a.name}/weights/best.pt")
