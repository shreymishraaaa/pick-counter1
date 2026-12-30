"""Optional body-pose model: finds wrists and shoulders of workers.

A bag touching a wrist or shoulder is stronger evidence of carrying than box
overlap alone. It costs a second inference, so it is off by default.
"""
import numpy as np
from ultralytics import YOLO

from config.loader import resolve
from detection.detector import iou_matrix, pick_device

CARRY_POINTS = [5, 6, 9, 10]  # COCO keypoints: shoulders, wrists


class PoseEstimator:
    def __init__(self, cfg: dict, device: str = "auto", imgsz: int = 640):
        self.model = YOLO(str(resolve(cfg["weights"])))
        self.device, self.imgsz = pick_device(device), imgsz

    def __call__(self, frame, person_boxes: np.ndarray) -> list:
        """Returns, per person box, an array of visible carry points (or None)."""
        out = [None] * len(person_boxes)
        r = self.model.predict(frame, imgsz=self.imgsz, conf=0.3, device=self.device, verbose=False)[0]
        if not len(person_boxes) or r.keypoints is None or len(r.boxes) == 0:
            return out
        iou = iou_matrix(np.asarray(person_boxes), r.boxes.xyxy.cpu().numpy())
        kp = r.keypoints.data.cpu().numpy()
        for i in range(len(person_boxes)):
            j = int(iou[i].argmax())
            if iou[i, j] > 0.5:
                pts = kp[j][CARRY_POINTS]
                out[i] = pts[pts[:, 2] > 0.4][:, :2]
        return out
