"""Step 5. Measure a model on the TEST videos it has never seen.

  python -m training.validate --weights runs/bags/<name>/weights/best.pt
"""
import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO

from detection.detector import pick_device

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="datasets/bags/data.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    m = YOLO(a.weights)
    r = m.val(data=a.data, split=a.split, imgsz=a.imgsz, device=pick_device(a.device), workers=2)
    per = {m.names[int(c)]: dict(zip(("precision", "recall", "mAP50", "mAP50_95"), map(lambda x: round(float(x), 4), r.class_result(i))))
           for i, c in enumerate(r.box.ap_class_index)}
    out = {"weights": a.weights, "split": a.split, "imgsz": a.imgsz, "measured_at": time.strftime("%F %T"),
           "per_class": per, "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4)}
    path = Path(a.weights).parent.parent / f"metrics_{a.split}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), "\nsaved to", path)
