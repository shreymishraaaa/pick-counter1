"""Runs one counting session in a background thread.

Loop: read frame -> AI engine -> save events -> publish picture and numbers.
Only one session runs at a time, which keeps memory use low on a 16 GB Mac.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid

import cv2
from sqlalchemy import case, func, select, update

from backend.evidence import EvidenceRecorder
from backend.totals import delivery_totals
from counting.engine import Engine
from counting.geometry import swapped
from database.db import Session
from database.models import Alert, Camera, CountingEvent, CountingSession, Delivery, DetectionEvent, now
from detection.detector import Detector
from detection.sources import open_source, shrink

log = logging.getLogger("runner")


class Runner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.lock = threading.RLock()          # protects start/stop
        self.thread: threading.Thread | None = None
        self.stop_flag, self.paused = threading.Event(), threading.Event()
        self.session_id: int | None = None
        self.jpeg: bytes | None = None
        self.jpeg_seq = 0
        self.detector: Detector | None = None
        self.new_layout: dict | None = None
        self.swap = threading.Event()
        self.stats = self._blank()

    @staticmethod
    def _blank():
        return {"state": "idle", "camera": "disconnected", "fps": 0.0, "infer_ms": 0.0, "frame": 0,
                "total_frames": 0, "bags": 0, "carried": 0, "persons": 0, "error": None}

    @property
    def active(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def get_detector(self) -> Detector:
        if self.detector is None:              # loaded once, then reused
            self.detector = Detector(self.cfg["detector"])
        return self.detector

    def recover(self):
        """After a crash, sessions still marked running become 'interrupted'."""
        with Session.begin() as db:
            db.execute(update(CountingSession).where(CountingSession.status.in_(["running", "paused"]))
                       .values(status="interrupted"))

    def start(self, session_id: int):
        with self.lock:
            if self.active:
                raise RuntimeError("Another session is already running. Stop it first.")
            with Session() as db:
                s = db.get(CountingSession, session_id)
                cam = db.get(Camera, s.camera_id)
                last_event = db.scalar(select(func.max(CountingEvent.frame)).where(CountingEvent.session_id == s.id))
            # Files continue after the last frame handled, so nothing is counted twice.
            begin = max(s.last_frame, last_event if last_event is not None else -1) + 1 if cam.kind == "file" else 0
            src = open_source(cam.kind, cam.uri, self.cfg["video"], begin)
            self.stop_flag.clear()
            self.paused.clear()
            self.new_layout, self.session_id, self.jpeg = None, session_id, None
            self.swap.clear()
            self.stats = {**self._blank(), "state": "loading_model", "camera": "connected", "total_frames": src.total}
            self._set_status(session_id, "running")
            self.thread = threading.Thread(target=self._run, args=(s, cam, src), daemon=True)
            self.thread.start()

    def pause(self):
        self.paused.set()
        self.stats["state"] = "paused"
        self._set_status(self.session_id, "paused")

    def resume(self):
        self.paused.clear()
        self.stats["state"] = "running"
        self._set_status(self.session_id, "running")

    def stop(self):
        with self.lock:
            self.stop_flag.set()
            self.paused.clear()
            if self.thread:
                self.thread.join(timeout=20)

    def swap_sides(self, sid: int):
        """Truck and warehouse were the wrong way round: fix line and counts."""
        if self.active and sid == self.session_id:
            self.swap.set()
            end = time.monotonic() + 5
            while self.swap.is_set() and self.active and not self.paused.is_set() and time.monotonic() < end:
                time.sleep(0.02)
        else:
            self.swap_saved(sid)

    @staticmethod
    def swap_saved(sid: int) -> dict:
        with Session.begin() as db:
            s = db.get(CountingSession, sid)
            cam = db.get(Camera, s.camera_id)
            if cam.layout == s.layout:
                cam.layout = swapped(s.layout)
            s.layout = swapped(s.layout)
            db.execute(update(CountingEvent).where(CountingEvent.session_id == sid).values(
                direction=case((CountingEvent.direction == "loading", "unloading"), else_="loading")))
            db.add(Alert(delivery_id=s.delivery_id, session_id=sid, level="info", kind="sides_swapped",
                         message="Truck and warehouse sides were swapped; this session's counts were corrected"))
            return s.layout

    def _set_status(self, sid, status):
        with Session.begin() as db:
            s = db.get(CountingSession, sid)
            s.status = status
            s.ended_at = now() if status in ("stopped", "interrupted") else None

    # ------------------------------------------------------------ worker thread
    def _run(self, s: CountingSession, cam: Camera, src):
        final = "stopped"
        try:
            self._loop(s, cam, src)
            if src.live and src.status == "lost":
                final = "interrupted"
        except Exception as e:                  # keep the server alive, tell the user
            log.exception("session %s failed", s.id)
            self.stats["error"] = f"{type(e).__name__}: {e}"
            final = "interrupted"
            self._alert(s, "critical", "session_error", self.stats["error"])
        finally:
            src.close()
            try:
                self._set_status(s.id, final)
            except Exception:
                log.exception("could not store final status")
            self.stats.update(state="finished" if final == "stopped" else final, camera="disconnected", fps=0.0)

    def _alert(self, s, level, kind, message):
        try:
            with Session.begin() as db:
                db.add(Alert(delivery_id=s.delivery_id, session_id=s.id, level=level, kind=kind, message=message))
        except Exception:
            log.exception("could not store alert")

    def _loop(self, s, cam, src):
        cfg = {**self.cfg, "counting": {**self.cfg["counting"], "mode": "bidirectional"}}  # both counters always run
        detector = self.get_detector()
        engine = recorder = None
        run, fps, last, last_db, last_pic = uuid.uuid4().hex, 0.0, time.monotonic(), 0.0, 0.0
        cam_state, t, index = "connected", 0.0, s.last_frame
        play = None                             # (clock, video time) where playback began
        self.stats["state"] = "paused" if self.paused.is_set() else "running"
        while not self.stop_flag.is_set():
            if self.paused.is_set():
                time.sleep(0.05)
                last = time.monotonic()
                play = None
                continue
            item = src.read()
            if src.status != cam_state:
                self.stats["camera"] = src.status
                if src.live:
                    self._alert(s, "info" if src.status == "connected" else "warning", "camera",
                                f"{cam.name}: {src.status}")
                cam_state = src.status
            if item is None:
                if src.status in ("ended", "lost"):
                    break
                continue
            frame, index, t = item
            if not src.live and self.cfg["video"]["file_realtime"]:
                # Wait if the AI is ahead of the video. If it is behind, no frame
                # is skipped: the video plays slower, but nothing is missed.
                if play is None or time.monotonic() - play[0] > t - play[1] + 0.25:
                    play = (time.monotonic(), t)
                self.stop_flag.wait(max(0.0, play[0] + t - play[1] - time.monotonic()))
            if engine is None:
                rate = src.fps / (1 if src.live else self.cfg["video"]["file_stride"])
                engine = Engine(cfg, s.layout, (frame.shape[1], frame.shape[0]), rate, detector)
                recorder = EvidenceRecorder(cfg["evidence"], rate)
            if self.new_layout:
                engine.set_layout(self.new_layout)
                self.new_layout = None
            if self.swap.is_set():              # done here so no event slips in between
                engine.swap_sides(self.swap_saved(s.id))
                self.swap.clear()
            res = engine.process(frame, index, t)
            clock = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(clock - last, 1e-3) if fps else 1 / max(clock - last, 1e-3)
            last = clock
            show = clock - last_pic >= 1 / self.cfg["video"]["stream_fps"]
            # Drawing is only done when somebody will see or store the picture.
            picture = engine.draw(frame, res) if show or res.events or cfg["evidence"]["clip"] else None
            if picture is not None:
                recorder.push(t, picture)
            recorder.flush(t)
            if res.events or clock - last_db >= 1:
                with Session.begin() as db:
                    for e in res.events:
                        row = CountingEvent(session_id=s.id, run=run, bag_id=e.bag_id, track_id=e.track_id,
                                            carrier_ids=e.carrier_ids, direction=e.direction, status=e.status,
                                            reasons=e.reasons, confidence=e.conf, frame=e.frame, video_time=e.t,
                                            box=e.box, path=e.path)
                        db.add(row)
                        db.flush()
                        recorder.snapshot(db, row.id, s.id, picture, t)
                    if clock - last_db >= 1:
                        last_db = clock
                        db.add(DetectionEvent(session_id=s.id, frame=index, objects=self._summary(res)))
                    if res.events or last_db == clock:
                        db.get(CountingSession, s.id).last_frame = index
            if show:
                last_pic = clock
                self.jpeg = cv2.imencode(".jpg", shrink(picture, self.cfg["video"]["stream_width"]),
                                         [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
                self.jpeg_seq += 1
            self.stats.update(fps=round(fps, 1), infer_ms=round(res.infer_ms, 1), frame=index,
                              bags=len(res.bags), carried=sum(bool(b.carriers) for b in res.bags),
                              persons=len(res.persons))
        if recorder:
            recorder.close(t)
        if cam.kind == "file":
            with Session.begin() as db:
                db.get(CountingSession, s.id).last_frame = index

    @staticmethod
    def _summary(res):
        r = lambda b: [round(float(v)) for v in b]
        return ([{"cls": "bag", "id": b.id, "track": b.track_id, "conf": round(b.conf, 2), "state": b.state,
                  "carriers": b.carriers, "box": r(b.box)} for b in res.bags]
                + [{"cls": p.cls, "id": p.id, "conf": round(p.conf, 2), "box": r(p.box)}
                   for p in res.persons + res.trucks])

    def snapshot(self) -> dict:
        """Everything the dashboard needs, sent over the WebSocket."""
        out = {**self.stats, "session_id": self.session_id, "active": self.active,
               "backend": self.detector.backend if self.detector else None,
               "device": self.detector.device if self.detector else None,
               "details": self.cfg["display"]["details"], "pilot": self.cfg["detector"].get("pilot", False)}
        if self.session_id:
            with Session() as db:
                s = db.get(CountingSession, self.session_id)
                if s:
                    d = db.get(Delivery, s.delivery_id)
                    out.update(delivery_id=d.id, delivery_code=d.delivery_code, mode=s.mode,
                               totals=delivery_totals(db, d))
        return out
