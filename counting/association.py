"""Decides which worker(s), if any, a bag belongs to in the current frame."""
import numpy as np


class Associator:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def reach(self, box):
        """Person box widened and raised to include shoulder and head loads."""
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        s = self.cfg["expand_side"] * w
        return np.array([x1 - s, y1 - self.cfg["expand_top"] * h, x2 + s, y2])

    def carriers(self, bag_box, persons, keypoints: dict | None = None) -> list[tuple[int, float]]:
        """Up to two (person_id, score), best first: two people can share a bag."""
        bx1, by1, bx2, by2 = bag_box
        area = max((bx2 - bx1) * (by2 - by1), 1e-6)
        cx = (bx1 + bx2) / 2
        found = []
        for p in persons:
            r = self.reach(p.box)
            iw, ih = min(bx2, r[2]) - max(bx1, r[0]), min(by2, r[3]) - max(by1, r[1])
            overlap = max(iw, 0) * max(ih, 0) / area
            if overlap < self.cfg["min_overlap"]:
                continue
            # Prefer the worker whose body is horizontally closest to the bag.
            off = abs(cx - (p.box[0] + p.box[2]) / 2) / max(p.box[2] - p.box[0], 1)
            score = overlap - 0.2 * min(off, 2)
            pts = (keypoints or {}).get(p.id)
            if pts is not None and len(pts):
                m = 0.15 * max(bx2 - bx1, by2 - by1)
                near = (pts[:, 0] > bx1 - m) & (pts[:, 0] < bx2 + m) & (pts[:, 1] > by1 - m) & (pts[:, 1] < by2 + m)
                score += 0.3 if near.any() else -0.1
            found.append((p.id, float(score)))
        return sorted(found, key=lambda x: -x[1])[:2]
