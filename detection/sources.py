"""One interface for every video source: webcam, USB, file, RTSP and URL streams.

Files are read frame by frame so nothing is skipped. Live sources are read in a
background thread that keeps only the newest frame, so the picture never lags,
and they reconnect by themselves after a drop.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2


class SourceError(RuntimeError):
    pass


def shrink(frame, max_width: int):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)


def _open(kind: str, uri: str):
    if kind in ("webcam", "usb"):
        cap = cv2.VideoCapture(int(uri), cv2.CAP_AVFOUNDATION) if hasattr(cv2, "CAP_AVFOUNDATION") else cv2.VideoCapture(int(uri))
    elif kind in ("rtsp", "stream"):
        cap = cv2.VideoCapture(uri, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000])
    else:
        cap = cv2.VideoCapture(uri)
    if not cap.isOpened():
        cap.release()
        hint = " On macOS allow camera access for your terminal in System Settings > Privacy & Security > Camera." \
            if kind in ("webcam", "usb") else " Check the address, user name and password, and that the camera is on the same network."
        raise SourceError(f"Cannot open {kind} source.{hint}")
    return cap


class FileSource:
    live = False

    def __init__(self, path: str, cfg: dict, start_frame: int = 0):
        if not Path(path).exists():
            raise SourceError(f"Video file not found: {path}")
        self.cap, self.cfg = _open("file", path), cfg
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.index, self.status = -1, "connected"
        while self.index < start_frame - 1 and self.cap.grab():  # exact, unlike seeking
            self.index += 1

    def read(self):
        """(frame, index, seconds) or None at the end of the file."""
        for _ in range(self.cfg["file_stride"] - 1):
            if self.cap.grab():
                self.index += 1
        ok, frame = self.cap.read()
        if not ok:
            self.status = "ended"
            return None
        self.index += 1
        return shrink(frame, self.cfg["max_width"]), self.index, self.index / self.fps

    def close(self):
        self.cap.release()


class LiveSource:
    live, total = True, 0

    def __init__(self, kind: str, uri: str, cfg: dict):
        self.kind, self.uri, self.cfg = kind, uri, cfg
        self.cap = _open(kind, uri)
        self.fps = min(self.cap.get(cv2.CAP_PROP_FPS) or 25.0, 60.0)
        self.status, self.index, self._seen = "connected", -1, -1
        self._frame, self._t, self._stop = None, 0.0, False
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        tries = 0
        while not self._stop:
            ok, frame = self.cap.read() if self.cap else (False, None)
            if ok:
                tries = 0
                with self._cond:
                    self._frame, self._t = shrink(frame, self.cfg["max_width"]), time.monotonic()
                    self.index += 1
                    self.status = "connected"
                    self._cond.notify_all()
                continue
            if self.cap:
                self.cap.release()
                self.cap = None
            tries += 1
            self.status = "reconnecting" if tries <= self.cfg["max_reconnects"] else "lost"
            if self.status == "lost":
                return
            time.sleep(self.cfg["reconnect_seconds"])
            try:
                self.cap = _open(self.kind, self.uri)
            except SourceError:
                pass

    def read(self, timeout: float = 1.0):
        """Newest frame, or None if nothing new arrived (check .status)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self.index != self._seen, timeout):
                return None
            self._seen = self.index
            return self._frame, self.index, self._t

    def close(self):
        self._stop = True
        self._thread.join(timeout=2)
        if self.cap and not self._thread.is_alive():
            self.cap.release()


def open_source(kind: str, uri: str, cfg: dict, start_frame: int = 0):
    return FileSource(uri, cfg, start_frame) if kind == "file" else LiveSource(kind, uri, cfg)
