"""Ties the pieces together: frame -> detect -> track -> count -> draw."""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from counting.counter import CARRIED, LOADING, STACKED, STATIONARY, UNLOADING, BagCounter, CountEvent
from counting.geometry import Layout
from detection.detector import Detector
from tracking.camera_motion import CameraMotion
from tracking.tracker import MultiClassTracker

# Colours are BGR because that is OpenCV's order.
GREEN, YELLOW, GREY, BLUE, WHITE = (80, 200, 60), (0, 200, 250), (150, 150, 150), (230, 160, 60), (240, 240, 240)
STATE_COLOR = {STATIONARY: GREY, STACKED: GREY, CARRIED: YELLOW, LOADING: BLUE, UNLOADING: GREEN}


@dataclass
class FrameResult:
    events: list[CountEvent]
    bags: list
    persons: list
    trucks: list
    infer_ms: float


class Engine:
    def __init__(self, cfg: dict, layout: dict, size: tuple[int, int], fps: float, detector: Detector | None = None):
        self.cfg, self.size = cfg, size
        self.detector = detector or Detector(cfg["detector"])
        self.pose = None
        if cfg["pose"]["enabled"]:
            from detection.pose import PoseEstimator     # needs PyTorch, so only loaded when used
            self.pose = PoseEstimator(cfg["pose"], cfg["detector"]["device"])
        self.tracker = MultiClassTracker(cfg["tracker"], fps)
        self.counter = BagCounter(cfg, self._layout(layout))
        self.camera = CameraMotion()
        self.keypoints, self.n = {}, 0
        self.flash: list[tuple[float, CountEvent]] = []

    def _layout(self, layout):
        return Layout(layout, *self.size, self.cfg["counting"]["margin_frac"])

    def set_layout(self, layout: dict):
        self.counter.set_layout(self._layout(layout))

    def swap_sides(self, layout: dict):
        self.counter.swap_sides(self._layout(layout))

    def process(self, frame: np.ndarray, index: int, t: float) -> FrameResult:
        t0 = time.perf_counter()
        det = self.detector(frame)
        by = {"person": [], "bag": [], "truck": []}
        for tr in self.tracker.update(det, frame):
            by[tr.cls].append(tr)
        if self.pose and self.n % self.cfg["pose"]["every_n_frames"] == 0:
            pts = self.pose(frame, np.array([p.box for p in by["person"]]).reshape(-1, 4))
            self.keypoints = {p.id: k for p, k in zip(by["person"], pts)}
        self.n += 1
        events = self.counter.update(index, t, by["bag"], by["person"], self.keypoints,
                                     self.camera(frame, [p.box for p in by["person"]]))
        self.flash = [(a, e) for a, e in self.flash if t - a < 1.5] + [(t, e) for e in events]
        bags = [b for b in self.counter.bags.values() if b.visible]
        return FrameResult(events, bags, by["person"], by["truck"], (time.perf_counter() - t0) * 1000)

    # ------------------------------------------------------------- drawing
    def draw(self, frame: np.ndarray, res: FrameResult) -> np.ndarray:
        """Clean view: only bags on the move are highlighted. The detailed view
        adds IDs, confidence and state to everything."""
        out, full = frame.copy(), self.cfg["display"]["details"]
        loads: dict[int, int] = {}
        for b in res.bags:
            for i in b.carriers[:1]:
                loads[i] = loads.get(i, 0) + 1
        active = [b for b in res.bags if b.state not in (STATIONARY, STACKED)]
        for b in res.bags:
            if b not in active:
                _box(out, b.box, GREY, f"bag {b.id} (t{b.track_id}) {b.conf:.2f} {b.state}" if full else "", 1)
        for v in res.trucks:
            if full:
                _box(out, v.box, (200, 120, 200), f"truck {v.id} {v.conf:.2f}", 1)
        for p in res.persons:
            n = loads.get(p.id, 0)
            _box(out, p.box, WHITE, f"person {p.id} {p.conf:.2f} " + (f"bags:{n}" if n else "no bag") if full else "", 1)
        for b in active:
            col = STATE_COLOR.get(b.state, YELLOW)
            _box(out, b.box, col, f"bag {b.id} (t{b.track_id}) {b.conf:.2f} {b.state}" if full else f"Bag {b.id}", 2)
            pts = np.array([x[1:3] for x in b.history if b.t - x[0] <= self.cfg["display"]["trail_seconds"]], np.int32)
            if len(pts) > 1:
                cv2.polylines(out, [pts], False, col, 2, cv2.LINE_AA)
        self._draw_layout(out)
        for _, e in self.flash if full else self.flash[-1:]:
            x1, y1, x2, y2 = map(int, e.box)
            col = GREEN if e.status == "confirmed" else YELLOW
            cv2.rectangle(out, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), col, 3)
            word = {"loading": "LOADED", "unloading": "UNLOADED"}[e.direction]
            _label(out, word if e.status == "confirmed" else f"{word}? review", x1, y2 + 24, col)
        return out

    def _draw_layout(self, out):
        lay = self.counter.layout
        if lay.type == "line":
            a, b = lay.a, lay.b
            cv2.line(out, a.astype(int).tolist(), b.astype(int).tolist(), YELLOW, 3)
            mid, d = (a + b) / 2, (b - a) / (np.hypot(*(b - a)) + 1e-9)
            to_b = np.array([-d[1], d[0]]) * -lay.sign         # points A -> B
            for way in (50, -50):                              # bags are counted both ways
                cv2.arrowedLine(out, mid.astype(int).tolist(), (mid + to_b * way).astype(int).tolist(), GREEN, 3, tipLength=.35)
            _label(out, "TRUCK", *(mid - to_b * 70).astype(int).tolist(), YELLOW)
            _label(out, "WAREHOUSE", *(mid + to_b * 70).astype(int).tolist(), YELLOW)
        else:
            for (name, poly), col in zip(lay.polys.items(), (BLUE, GREEN)):
                pts = poly.astype(np.int32)
                cv2.polylines(out, [pts], True, col, 2)
                _label(out, "TRUCK" if name == "A" else "WAREHOUSE", *pts.mean(0).astype(int).tolist(), col)


def _label(img, text, x, y, col):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    y = max(y, h + 4)
    cv2.rectangle(img, (x, y - h - 5), (x + w + 4, y + 3), (25, 25, 25), -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


def _box(img, box, col, text, thick):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
    if text:
        _label(img, text, x1, y1 - 2, col)
