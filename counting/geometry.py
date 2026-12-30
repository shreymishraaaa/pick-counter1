"""Turns a point in the picture into "side A", "side B" or "in between".

Coordinates in the config are fractions (0-1) of the picture size, so the same
layout works at any resolution. Zone A = truck/source, Zone B = warehouse.
"""
from __future__ import annotations

import cv2
import numpy as np


def _side(p, a, b) -> float:
    """Signed distance from p to the infinite line a->b, in pixels."""
    d = b - a
    return float((d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / (np.hypot(*d) + 1e-9))


def segments_cross(p, q, a, b) -> bool:
    return _side(p, a, b) * _side(q, a, b) <= 0 and _side(a, p, q) * _side(b, p, q) <= 0


def swapped(layout: dict) -> dict:
    """The same drawing with side A and side B exchanged."""
    if layout["type"] == "line":
        return {**layout, "flip": not layout.get("flip", False)}
    return {**layout, "zone_a": layout["zone_b"], "zone_b": layout["zone_a"]}


class Layout:
    """layout = {"type": "line", "line": [[x,y],[x,y]], "flip": false}
         or    {"type": "zones", "zone_a": [[x,y],...], "zone_b": [[x,y],...]}

    For a line, side A is on the left when walking from the first point to the
    second; "flip" swaps the sides.
    """

    def __init__(self, layout: dict, width: int, height: int, margin_frac: float):
        self.raw, self.type = layout, layout.get("type")
        self.margin = margin_frac * float(np.hypot(width, height))
        scale = np.array([width, height], float)
        if self.type == "line":
            pts = np.array(layout["line"], float)
            if pts.shape != (2, 2) or np.allclose(pts[0], pts[1]):
                raise ValueError("A line needs two different points")
            self.a, self.b = pts * scale
            self.sign = 1 if layout.get("flip") else -1
        elif self.type == "zones":
            self.polys = {}
            for key, name in (("zone_a", "A"), ("zone_b", "B")):
                pts = np.array(layout.get(key) or [], float)
                if pts.ndim != 2 or len(pts) < 3:
                    raise ValueError(f"{key} needs at least 3 points")
                self.polys[name] = (pts * scale).astype(np.float32)
        else:
            raise ValueError("Layout type must be 'line' or 'zones'")

    def locate(self, p) -> str | None:
        """'A' or 'B' only when clearly inside (beyond the margin), else None."""
        if self.type == "line":
            s = _side(np.asarray(p, float), self.a, self.b) * self.sign
            return "A" if s >= self.margin else "B" if s <= -self.margin else None
        d = {k: cv2.pointPolygonTest(v, (float(p[0]), float(p[1])), True) for k, v in self.polys.items()}
        best = max(d, key=d.get)
        return best if d[best] >= self.margin else None

    def gap(self, p, origin: str) -> float:
        """Distance in pixels from p to the line, or to the zone opposite `origin`."""
        p = np.asarray(p, float)
        if self.type == "line":
            d = self.b - self.a
            k = np.clip(np.dot(p - self.a, d) / np.dot(d, d), 0, 1)
            return float(np.hypot(*(p - (self.a + k * d))))
        other = self.polys["B" if origin == "A" else "A"]
        return max(0.0, -cv2.pointPolygonTest(other, (float(p[0]), float(p[1])), True))

    def passes_gate(self, p, q, reach: float = 0.0) -> bool:
        """For a line, the bag must cross the drawn segment, not walk around it.
        `reach` (pixels) lengthens both ends: a bag whose edge passes over the end
        of the line has crossed it, even if its centre is just outside."""
        if self.type != "line":
            return True
        d = self.b - self.a
        d = d / np.hypot(*d) * reach
        return segments_cross(np.asarray(p, float), np.asarray(q, float), self.a - d, self.b + d)
