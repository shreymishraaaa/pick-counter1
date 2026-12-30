"""Measures how far the camera itself moved between two frames.

Without this, a shaking or hand-held camera makes every parked bag look as if
it is moving. Small background points are followed from frame to frame; the
middle (median) shift of all points is the camera's movement.
"""
import cv2
import numpy as np


class CameraMotion:
    WIDTH = 320                                  # a small picture is enough and fast

    def __init__(self):
        self.prev = None

    def __call__(self, frame, people) -> np.ndarray:
        scale = self.WIDTH / frame.shape[1]
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        prev, self.prev = self.prev, gray
        if prev is None:
            return np.zeros(2)
        mask = np.full(prev.shape, 255, np.uint8)
        for b in people:                         # people move on their own: ignore them
            x1, y1, x2, y2 = (np.asarray(b) * scale).astype(int)
            mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 0
        pts = cv2.goodFeaturesToTrack(prev, 150, 0.01, 8, mask=mask)
        if pts is None or len(pts) < 10:
            return np.zeros(2)
        new, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
        move = (new - pts)[ok.ravel() == 1].reshape(-1, 2)
        return np.median(move, axis=0) / scale if len(move) >= 10 else np.zeros(2)
