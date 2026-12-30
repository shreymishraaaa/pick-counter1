"""A small ByteTrack that needs only NumPy and lap, for servers without PyTorch.

Confident detections are matched first; weak ones may then only continue
objects that are already known. A Kalman filter predicts where each box moves.
"""
from __future__ import annotations

import lap
import numpy as np

from detection.detector import iou_matrix


def _match(cost: np.ndarray, limit: float):
    """Pairs with the lowest total cost, plus the unmatched rows and columns."""
    n, m = cost.shape
    if not n or not m:
        return [], list(range(n)), list(range(m))
    _, x, y = lap.lapjv(cost, extend_cost=True, cost_limit=limit)
    return ([(i, int(j)) for i, j in enumerate(x) if j >= 0],
            [i for i in range(n) if x[i] < 0], [j for j in range(m) if y[j] < 0])


class _Track:
    def __init__(self, box, conf):
        self.x = self._measure(box)              # centre x, centre y, width / height, height
        self.v = np.zeros(4)
        h = self.x[3]
        p, v = self._noise(h)
        # Covariance of position, position-velocity and velocity, per coordinate.
        self.pp, self.pv, self.vv = (2 * p) ** 2, np.zeros(4), (10 * v) ** 2
        self.pp[2], self.vv[2] = 1e-4, 1e-10
        self.id, self.conf, self.active, self.lost, self.seen = 0, conf, False, False, 0

    @staticmethod
    def _measure(b):
        w, h = max(b[2] - b[0], 1e-3), max(b[3] - b[1], 1e-3)
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, w / h, h], float)

    @staticmethod
    def _noise(h):
        return np.array([h / 20, h / 20, 1e-2, h / 20]), np.array([h / 160, h / 160, 1e-5, h / 160])

    @property
    def box(self):
        cx, cy, a, h = self.x
        return np.array([cx - a * h / 2, cy - h / 2, cx + a * h / 2, cy + h / 2])

    def predict(self):
        p, v = self._noise(self.x[3])
        if self.lost:
            self.v[3] = 0
        self.x = self.x + self.v
        self.pp = self.pp + 2 * self.pv + self.vv + p ** 2
        self.pv = self.pv + self.vv
        self.vv = self.vv + v ** 2

    def update(self, box, conf, frame):
        r, _ = self._noise(self.x[3])
        r[2] = 0.1
        s = self.pp + r ** 2
        k, kv = self.pp / s, self.pv / s
        d = self._measure(box) - self.x
        self.x, self.v = self.x + k * d, self.v + kv * d
        self.pp, self.pv, self.vv = self.pp - k * self.pp, self.pv - k * self.pv, self.vv - kv * self.pv
        self.conf, self.seen, self.lost, self.active = conf, frame, False, True


class LiteByteTracker:
    def __init__(self, args):
        self.a, self.tracks, self.frame, self.next_id = args, [], 0, 1

    def _new_id(self, t):
        t.id, self.next_id = self.next_id, self.next_id + 1

    def update(self, boxes: np.ndarray, conf: np.ndarray) -> list[_Track]:
        self.frame += 1
        a = self.a
        strong = np.flatnonzero(conf >= a.track_high_thresh)
        weak = np.flatnonzero((conf > a.track_low_thresh) & (conf < a.track_high_thresh))
        known = [t for t in self.tracks if t.active]
        fresh = [t for t in self.tracks if not t.active]      # seen once, not confirmed yet
        for t in known:
            t.predict()

        def cost(tracks, idx, fuse):
            if not len(tracks) or not len(idx):
                return np.zeros((len(tracks), len(idx)))
            sim = iou_matrix(np.array([t.box for t in tracks]), boxes[idx])
            return 1 - (sim * conf[idx] if fuse else sim)

        def apply(tracks, idx, pairs):
            for i, j in pairs:
                tracks[i].update(boxes[idx[j]], float(conf[idx[j]]), self.frame)

        pairs, left, free = _match(cost(known, strong, a.fuse_score), a.match_thresh)
        apply(known, strong, pairs)
        rest = [known[i] for i in left if not known[i].lost]
        pairs, left, _ = _match(cost(rest, weak, False), 0.5)
        apply(rest, weak, pairs)
        for i in left:
            rest[i].lost = True
        strong = strong[free]
        pairs, left, free = _match(cost(fresh, strong, a.fuse_score), 0.7)
        apply(fresh, strong, pairs)
        dropped = {id(fresh[i]) for i in left}
        self.tracks = [t for t in self.tracks if id(t) not in dropped
                       and not (t.lost and self.frame - t.seen > a.track_buffer)]
        for j in strong[free]:
            if conf[j] >= a.new_track_thresh:
                t = _Track(boxes[j], float(conf[j]))
                self._new_id(t)
                t.seen, t.active = self.frame, self.frame == 1
                self.tracks.append(t)
        self._drop_copies()
        return [t for t in self.tracks if t.active and not t.lost]

    def _drop_copies(self):
        """A lost and a visible track on the same object: keep the older one."""
        on = [t for t in self.tracks if t.active and not t.lost]
        off = [t for t in self.tracks if t.lost]
        if on and off:
            iou = iou_matrix(np.array([t.box for t in on]), np.array([t.box for t in off]))
            gone = {id(off[j] if on[i].id < off[j].id else on[i]) for i, j in zip(*np.where(iou > 0.85))}
            self.tracks = [t for t in self.tracks if id(t) not in gone]
