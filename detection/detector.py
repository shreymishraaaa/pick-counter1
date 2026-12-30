"""Finds people, bags and trucks in one frame using a real YOLO model.

Three interchangeable backends:
  custom    - your own model trained on sacks (best; see training/)
  openvocab - YOLOE-26, which looks for text prompts such as "sack". It works
              without training but its accuracy on industrial bags is unproven.
  coco      - stock YOLO26. It has NO sack class; backpack/handbag/suitcase
              are used as stand-ins. Only useful for smoke tests.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

# Lets PyTorch run the few operations MPS lacks on the CPU instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np

try:
    import torch
    from ultralytics import YOLO
except ModuleNotFoundError:      # small server: the exported ONNX model is used instead
    torch = YOLO = None

from config.loader import resolve

CLASSES = ("person", "bag", "truck")
COCO_MAP = {"person": "person", "truck": "truck", "backpack": "bag", "handbag": "bag", "suitcase": "bag"}
CUSTOM_ALIASES = {"sack": "bag", "bags": "bag", "worker": "person"}


@dataclass
class Detections:
    """Boxes are x1,y1,x2,y2 in pixels; `cls` indexes CLASSES."""
    boxes: np.ndarray
    conf: np.ndarray
    cls: np.ndarray

    def of(self, name: str) -> "Detections":
        m = self.cls == CLASSES.index(name)
        return Detections(self.boxes[m], self.conf[m], self.cls[m])

    def __len__(self):
        return len(self.boxes)


def pick_device(wanted: str = "auto") -> str:
    if wanted != "auto":
        return wanted
    if torch is None:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class Detector:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.device = pick_device(cfg["device"])
        backend = cfg["backend"]
        if backend == "auto":
            backend = "custom" if self._file("custom").exists() else "openvocab"
        self.backend = backend
        weights = self._file(backend)
        if not weights.exists():
            raise FileNotFoundError(f"Model file missing: {weights}. Run: python scripts/download_models.py")
        if YOLO is None:
            from detection.onnx_model import OnnxModel
            self.model = OnnxModel(str(weights))
        else:
            self.model = YOLO(str(weights))
        if backend == "openvocab":
            names, targets = [], []
            for cls, prompts in cfg["prompts"].items():
                for p in prompts:
                    names.append(p)
                    targets.append(cls)
            self._set_prompts(names)
            self.id_map = {i: CLASSES.index(c) for i, c in enumerate(targets)}
        else:
            table = COCO_MAP if backend == "coco" else {**{c: c for c in CLASSES}, **CUSTOM_ALIASES}
            self.id_map = {i: CLASSES.index(table[n.lower()])
                           for i, n in self.model.names.items() if n.lower() in table}
        if CLASSES.index("bag") not in self.id_map.values():
            raise ValueError(f"{weights.name} has no bag class. Its classes: {self.model.names}")
        self.min_conf = np.array([cfg["conf"][c] for c in CLASSES])

    def _file(self, backend: str):
        path = resolve(self.cfg[f"{backend}_weights"])
        return path if YOLO else path.with_suffix(".onnx")

    def _set_prompts(self, names: list[str]) -> None:
        """Turn prompts into embeddings once, then cache them on disk so the
        large text encoder is not needed (or loaded into memory) again."""
        cache = resolve("models/prompt_cache.pt")
        saved = torch.load(cache, weights_only=True) if cache.exists() else {}
        key = f"{self.cfg['openvocab_weights']}|" + "|".join(names)
        if key not in saved:
            cwd = os.getcwd()
            os.chdir(resolve("models"))  # the text encoder downloads into the cwd
            try:
                saved[key] = self.model.get_text_pe(names).cpu()
            finally:
                os.chdir(cwd)
            torch.save(saved, cache)
        self.model.set_classes(names, saved[key])

    def __call__(self, frame: np.ndarray) -> Detections:
        c = self.cfg
        if YOLO is None:
            boxes, conf, raw = self.model(frame, c["imgsz"], float(self.min_conf.min()))
            known = np.isin(raw, list(self.id_map))
            return self._clean(boxes[known], conf[known], raw[known])
        # agnostic_nms: "sack" and "rice bag" on the same object become one box.
        r = self.model.predict(frame, imgsz=c["imgsz"], conf=float(self.min_conf.min()), iou=c["iou_nms"],
                               device=self.device, verbose=False,
                               classes=list(self.id_map))[0]
        b = r.boxes
        return self._clean(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int))

    def _clean(self, boxes, conf, raw) -> Detections:
        cls = np.array([self.id_map[i] for i in raw], dtype=int)
        keep = conf >= self.min_conf[cls] if len(cls) else np.zeros(0, bool)
        boxes, conf, cls = boxes[keep], conf[keep], cls[keep]
        keep = dedupe(boxes, conf, cls, self.cfg["iou_nms"])
        return Detections(boxes[keep], conf[keep], cls[keep])


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def dedupe(boxes, conf, cls, thr) -> np.ndarray:
    """Remove same-class duplicate boxes (several prompts can hit one bag)."""
    keep: list[int] = []
    if len(boxes) == 0:
        return np.array(keep, dtype=int)
    iou = iou_matrix(boxes, boxes)
    for i in np.argsort(-conf):
        if all(cls[i] != cls[j] or iou[i, j] < thr for j in keep):
            keep.append(int(i))
    return np.array(keep, dtype=int)
