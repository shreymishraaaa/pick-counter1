"""Make the light copy of the model that small servers (Render) use.

  python -m training.export_onnx        (needs: pip install onnx)
"""
import sys

from ultralytics import YOLO

from config.loader import resolve

src = sys.argv[1] if len(sys.argv) > 1 else "models/bag_best.pt"
print(YOLO(str(resolve(src))).export(format="onnx", dynamic=True, imgsz=640, simplify=False))
