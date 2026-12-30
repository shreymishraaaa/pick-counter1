"""ByteTrack wrapper: gives each object a temporary ID that lasts across frames.

One tracker per class, so a bag can never take over a worker's ID.
"""
from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass

import numpy as np

try:
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
except ModuleNotFoundError:      # small server without PyTorch
    BYTETracker = None

from detection.detector import CLASSES, Detections


@dataclass
class Track:
    id: int
    box: np.ndarray
    conf: float
    cls: str


class MultiClassTracker:
    def __init__(self, cfg: dict, fps: float):
        args = Namespace(track_high_thresh=cfg["high_thresh"], track_low_thresh=cfg["low_thresh"],
                         new_track_thresh=cfg["new_track_thresh"], match_thresh=cfg["match_thresh"],
                         track_buffer=max(1, round(cfg["buffer_seconds"] * fps)), fuse_score=True)
        if BYTETracker is None:
            from tracking.lite import LiteByteTracker
            self.trackers = {c: LiteByteTracker(args) for c in CLASSES}
        else:
            self.trackers = {c: BYTETracker(args) for c in CLASSES}

    def update(self, det: Detections, frame: np.ndarray) -> list[Track]:
        out = []
        for name, tracker in self.trackers.items():
            d = det.of(name)
            if BYTETracker is None:
                out += [Track(t.id, t.box, t.conf, name) for t in tracker.update(d.boxes, d.conf)]
                continue
            data = np.concatenate([d.boxes, d.conf[:, None], d.cls[:, None]], axis=1).astype(np.float32)
            for row in tracker.update(Boxes(data, frame.shape[:2]), frame):
                out.append(Track(int(row[4]), np.asarray(row[:4], float), float(row[5]), name))
        return out
