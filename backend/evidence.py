"""Saves a picture and a short clip around each counted bag."""
from __future__ import annotations

import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from config.loader import ROOT, resolve
from database.db import Session
from database.models import Evidence

log = logging.getLogger("evidence")


class EvidenceRecorder:
    def __init__(self, cfg: dict, fps: float):
        self.cfg, self.fps = cfg, max(fps, 1.0)
        self.dir = resolve(cfg["dir"])
        # Frames are kept as small JPEGs so the buffer uses little memory.
        self.buffer: deque[tuple[float, bytes]] = deque()
        # Saving a clip takes about half a second, so a helper thread does it
        # while the main loop keeps counting.
        self.writer = ThreadPoolExecutor(1)
        self.waiting: list[tuple[float, int, str]] = []

    def push(self, t: float, frame):
        if not self.cfg["clip"]:
            return
        h, w = frame.shape[:2]
        cw = min(self.cfg["clip_width"], w) // 2 * 2
        small = cv2.resize(frame, (cw, round(h * cw / w) // 2 * 2))
        self.buffer.append((t, cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()))
        keep = self.cfg["clip_seconds_before"] + self.cfg["clip_seconds_after"]
        while self.buffer and t - self.buffer[0][0] > keep:
            self.buffer.popleft()

    def snapshot(self, db, event_id: int, session_id: int, frame, t: float):
        folder = self.dir / f"session_{session_id}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"event_{event_id}.jpg"
        cv2.imwrite(str(path), frame)
        db.add(Evidence(event_id=event_id, kind="image", path=self._rel(path)))
        if self.cfg["clip"]:
            self.waiting.append((t + self.cfg["clip_seconds_after"], event_id, str(folder / f"event_{event_id}.mp4")))

    def flush(self, t: float, force: bool = False):
        ready = [w for w in self.waiting if force or t >= w[0]]
        self.waiting = [w for w in self.waiting if w not in ready]
        for _, event_id, path in ready:
            if len(self.buffer) >= 2:
                self.writer.submit(self._write, event_id, path, list(self.buffer))

    def close(self, t: float):
        """Save the last clips and wait until everything is on disk."""
        self.flush(t, force=True)
        self.writer.shutdown(wait=True)

    def _write(self, event_id: int, path: str, buffer: list):
        try:
            frames = [cv2.imdecode(np.frombuffer(b, np.uint8), 1) for _, b in buffer]
            span = buffer[-1][0] - buffer[0][0]
            fps = (len(frames) - 1) / span if span > 0 else self.fps
            size = (frames[0].shape[1], frames[0].shape[0])
            out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), fps, size)  # plays in browsers
            if not out.isOpened():
                raise RuntimeError(f"cannot write {path}")
            for f in frames:
                out.write(f)
            out.release()
            with Session.begin() as db:
                db.add(Evidence(event_id=event_id, kind="clip", path=self._rel(path)))
        except Exception:                       # a lost clip must not stop counting
            log.exception("evidence clip for event %s failed", event_id)

    @staticmethod
    def _rel(path) -> str:
        from pathlib import Path
        p = Path(path)
        return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
