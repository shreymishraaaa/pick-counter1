"""FastAPI server: the bridge between the AI engine, database and dashboard."""
from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
import subprocess
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import cv2
from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select

from backend.auth import HEALTH, PasswordGate
from backend.runner import Runner
from backend.totals import delivery_totals
from config.loader import ROOT, load_settings
from counting.geometry import Layout
from database.db import Session, init_db
from database.models import (Alert, Camera, CountingEvent, CountingSession, Delivery, Evidence, ManualCorrection,
                             now)
from detection.sources import SourceError, open_source

cfg = load_settings()
runner = Runner(cfg)
UPLOADS = ROOT / "videos" / "uploads"


@asynccontextmanager
async def lifespan(_):
    init_db()
    runner.recover()
    yield
    await asyncio.to_thread(runner.stop)


app = FastAPI(title="Bag counter", lifespan=lifespan)
app.add_middleware(PasswordGate)


@app.get(HEALTH)
def health():
    """Lets the hosting service see that the app is up; needs no password."""
    return {"ok": True}


Kind = Literal["webcam", "usb", "file", "rtsp", "stream"]
Direction = Literal["loading", "unloading"]
Mode = Literal["loading", "unloading", "bidirectional"]


class CameraIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    kind: Kind
    uri: str = Field(min_length=1)


class DeliveryIn(BaseModel):
    delivery_code: str = Field(min_length=1, max_length=80)
    truck_number: str = ""
    supplier: str = ""
    bag_type: str = ""
    expected: int = Field(gt=0, le=1_000_000)
    operation: Mode
    scheduled_at: datetime | None = None


class SessionIn(BaseModel):
    delivery_id: int
    camera_id: int


class CorrectionIn(BaseModel):
    direction: Direction
    delta: int = Field(ge=-100_000, le=100_000)
    reason: str = Field(min_length=3)
    operator: str = Field(min_length=1)


class ResetIn(BaseModel):
    confirm: bool
    reason: str = Field(min_length=3)
    operator: str = Field(min_length=1)


class ReviewIn(BaseModel):
    approve: bool
    operator: str = Field(min_length=1)


def row(x) -> dict:
    return {c.name: getattr(x, c.name) for c in x.__table__.columns}


def camera_row(c: Camera) -> dict:
    """Passwords inside RTSP addresses are never sent to the browser."""
    return {**row(c), "uri": re.sub(r"//([^:/@]+):[^@]+@", r"//\1:***@", c.uri)}


def find(db, model, id_):
    x = db.get(model, id_)
    if x is None:
        raise HTTPException(404, f"{model.__name__} {id_} not found")
    return x


# ---------------------------------------------------------------- cameras
@app.get("/api/cameras")
def cameras():
    with Session() as db:
        return [camera_row(c) for c in db.scalars(select(Camera).order_by(Camera.id.desc()))]


@app.post("/api/cameras")
def add_camera(body: CameraIn):
    if body.kind in ("webcam", "usb") and not body.uri.isdigit():
        raise HTTPException(422, "Webcam/USB sources use a number: 0, 1, 2 ...")
    if body.kind in ("rtsp", "stream") and not re.match(r"^(rtsps?|https?|rtmp)://", body.uri):
        raise HTTPException(422, "Address must start with rtsp://, rtmp:// or http(s)://")
    if body.kind == "file":
        raise HTTPException(422, "Upload the video instead")
    if re.match(r"^https?://([\w-]+\.)*(youtube\.com|youtu\.be|instagram\.com|facebook\.com|tiktok\.com)/", body.uri, re.I):
        raise HTTPException(422, "This is a web page, not a camera stream, so it cannot be opened. "
                                 "If you have the video as a file, add it under Video file.")
    with Session() as db:                     # the same camera is never saved twice
        old = db.scalar(select(Camera).where(Camera.kind.in_(("webcam", "usb") if body.uri.isdigit() else (body.kind,)),
                                             Camera.uri == body.uri))
        if old and old.layout:
            return camera_row(old)
    if not runner.active:                     # only save a source that really works
        _picture(body.kind, body.uri)
    with Session.begin() as db:
        c = db.get(Camera, old.id) if old else Camera(**body.model_dump())
        # A line down the middle, so counting can start at once; it can be redrawn.
        c.layout = c.layout or {"type": "line", "line": [[0.5, 0.02], [0.5, 0.98]], "flip": True}
        db.add(c)
        db.flush()
        return camera_row(c)


@app.get("/api/devices")
def devices():
    """Cameras connected to this Mac (built-in, USB, or an iPhone nearby)."""
    try:
        out = subprocess.run(["system_profiler", "SPCameraDataType", "-json"], capture_output=True, timeout=15).stdout
        found = json.loads(out).get("SPCameraDataType", [])
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []
    # OpenCV numbers the cameras in the order of their unique IDs.
    found.sort(key=lambda d: d.get("spcamera_unique-id", ""))
    return [{"index": i, "name": d.get("_name", f"Camera {i}")} for i, d in enumerate(found)]


@app.delete("/api/cameras/{cid}")
def remove_camera(cid: int):
    with Session.begin() as db:
        c = find(db, Camera, cid)
        if db.scalar(select(CountingSession.id).where(CountingSession.camera_id == cid).limit(1)):
            raise HTTPException(409, "This source has saved counts, so it is kept for the history")
        if c.kind == "file" and Path(c.uri).parent == UPLOADS:
            Path(c.uri).unlink(missing_ok=True)   # our own uploaded copy, not the user's original
        db.delete(c)
    return {"ok": True}


@app.post("/api/upload")
def upload(file: UploadFile):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".mp4", ".mov", ".avi"):
        raise HTTPException(415, "Only MP4, MOV and AVI videos are supported")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / f"{uuid.uuid4().hex}{ext}"
    with path.open("wb") as f:
        while chunk := file.file.read(1 << 20):
            f.write(chunk)
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if not ok:
        path.unlink()
        raise HTTPException(422, "The file could not be read as a video")
    with Session.begin() as db:
        c = Camera(name=Path(file.filename).name[:120], kind="file", uri=str(path))
        db.add(c)
        db.flush()
        return camera_row(c)


@app.get("/api/cameras/{cid}/frame")
def camera_frame(cid: int):
    """One still picture to draw the counting line on."""
    with Session() as db:
        c = find(db, Camera, cid)
    if runner.active and c.kind != "file":
        raise HTTPException(409, "Stop the running session first")
    return Response(cv2.imencode(".jpg", _picture(c.kind, c.uri))[1].tobytes(), media_type="image/jpeg")


def _picture(kind: str, uri: str):
    try:
        src = open_source(kind, uri, cfg["video"])
    except SourceError as e:
        raise HTTPException(503, str(e))
    try:
        item = src.read(5.0) if src.live else src.read()
        if src.live:                          # webcams start dark; take a later frame
            for _ in range(10):
                item = src.read() or item
    finally:
        src.close()
    if item is None:
        raise HTTPException(503, "The source opened but sent no picture")
    return item[0]


@app.put("/api/cameras/{cid}/layout")
def set_layout(cid: int, layout: dict):
    try:
        Layout(layout, 1000, 1000, 0.01)      # validate before saving
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(422, f"Invalid layout: {e}")
    with Session.begin() as db:
        c = find(db, Camera, cid)
        c.layout = layout
        s = db.get(CountingSession, runner.session_id) if runner.active else None
        if s and s.camera_id == cid:
            s.layout = layout
            runner.new_layout = layout
        db.flush()
        return camera_row(c)


# ---------------------------------------------------------------- deliveries
@app.get("/api/deliveries")
def deliveries():
    with Session() as db:
        return [{**row(d), "totals": delivery_totals(db, d)}
                for d in db.scalars(select(Delivery).order_by(Delivery.id.desc()).limit(200))]


@app.post("/api/deliveries")
def add_delivery(body: DeliveryIn):
    with Session.begin() as db:
        # The same ID may be used again: each use is a fresh count, "3", "3 (2)", ...
        base, code, n = body.delivery_code.strip(), body.delivery_code.strip(), 1
        while db.scalar(select(Delivery.id).where(Delivery.delivery_code == code)):
            n += 1
            code = f"{base[:72]} ({n})"
        d = Delivery(**{**body.model_dump(exclude_none=True), "delivery_code": code})
        db.add(d)
        db.flush()
        return {**row(d), "totals": delivery_totals(db, d)}


@app.get("/api/deliveries/{did}")
def delivery(did: int):
    with Session() as db:
        d = find(db, Delivery, did)
        ev = db.scalars(select(CountingEvent).join(CountingSession, CountingSession.id == CountingEvent.session_id)
                        .where(CountingSession.delivery_id == did).order_by(CountingEvent.id.desc()).limit(200)).all()
        files: dict[int, list] = {}
        for e in db.scalars(select(Evidence).where(Evidence.event_id.in_([x.id for x in ev]))):
            files.setdefault(e.event_id, []).append({"id": e.id, "kind": e.kind})
        q = lambda m: [row(x) for x in db.scalars(select(m).where(m.delivery_id == did).order_by(m.id.desc()))]
        return {**row(d), "totals": delivery_totals(db, d), "events": [{**row(x), "evidence": files.get(x.id, [])} for x in ev],
                "corrections": q(ManualCorrection), "alerts": q(Alert), "sessions": q(CountingSession)}


@app.post("/api/deliveries/{did}/complete")
def complete(did: int):
    """Only here can a shortage become official."""
    with Session.begin() as db:
        d = find(db, Delivery, did)
        if d.status == "completed":
            raise HTTPException(409, "Already completed")
        s = db.get(CountingSession, runner.session_id) if runner.active else None
        if s and s.delivery_id == did:
            raise HTTPException(409, "Stop the running session first")
        d.status, d.completed_at = "completed", now()
        t = delivery_totals(db, d)
        if t["status"] == "shortage":
            db.add(Alert(delivery_id=did, level="critical", kind="shortage",
                         message=f"Shortage detected: {t['missing']} of {t['expected']} bags missing"))
        elif t["status"] == "excess":
            db.add(Alert(delivery_id=did, level="warning", kind="excess", message=f"{t['extra']} extra bags"))
        return {**row(d), "totals": t}


@app.post("/api/deliveries/{did}/corrections")
def correct(did: int, body: CorrectionIn):
    if body.delta == 0:
        raise HTTPException(422, "Correction cannot be zero")
    with Session.begin() as db:
        d = find(db, Delivery, did)
        t = delivery_totals(db, d)
        if t["loaded" if body.direction == "loading" else "unloaded"] + body.delta < 0:
            raise HTTPException(422, "The total cannot become negative")
        db.add(ManualCorrection(delivery_id=did, **body.model_dump()))
        db.flush()
        return delivery_totals(db, d)


@app.post("/api/deliveries/{did}/reset")
def reset(did: int, body: ResetIn):
    """Sets totals to zero by adding opposite corrections; history is kept."""
    if not body.confirm:
        raise HTTPException(422, "Reset must be confirmed")
    with Session.begin() as db:
        d = find(db, Delivery, did)
        t = delivery_totals(db, d)
        for key, direction in (("loaded", "loading"), ("unloaded", "unloading")):
            if t[key]:
                db.add(ManualCorrection(delivery_id=did, direction=direction, delta=-t[key], kind="reset",
                                        reason=body.reason, operator=body.operator))
        db.flush()
        return delivery_totals(db, d)


@app.post("/api/events/{eid}/review")
def review(eid: int, body: ReviewIn):
    with Session.begin() as db:
        e = find(db, CountingEvent, eid)
        if e.status != "pending":
            raise HTTPException(409, "Only pending events can be reviewed")
        e.status = "confirmed" if body.approve else "rejected"
        e.reviewed_by, e.reviewed_at = body.operator, now()
        return row(e)


@app.get("/api/evidence/{vid}")
def evidence(vid: int):
    with Session() as db:
        path = ROOT / find(db, Evidence, vid).path
    if not path.exists():
        raise HTTPException(404, "Evidence file is missing on disk")
    return FileResponse(path)


def _csv(name: str, rows: list[dict]) -> Response:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, rows[0].keys())
        w.writeheader()
        # A leading ' stops spreadsheets from running text that starts with = + - @
        w.writerows({k: "'" + v if isinstance(v, str) and v[:1] in "=+-@" and v else v for k, v in r.items()} for r in rows)
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/reports/deliveries.csv")
def report_all():
    return _csv("deliveries.csv", [{**{k: v for k, v in d.items() if k != "totals"},
                                    **{f"total_{k}": v for k, v in d["totals"].items()}} for d in deliveries()])


@app.get("/api/reports/deliveries/{did}.csv")
def report_one(did: int):
    with Session() as db:
        d = find(db, Delivery, did)
        ev = db.scalars(select(CountingEvent).join(CountingSession, CountingSession.id == CountingEvent.session_id)
                        .where(CountingSession.delivery_id == did).order_by(CountingEvent.id))
        keep = ("id", "session_id", "created_at", "video_time", "frame", "direction", "status", "reasons", "bag_id",
                "track_id", "carrier_ids", "confidence", "reviewed_by")
        rows = [{"delivery": d.delivery_code, "source": "camera", **{k: getattr(e, k) for k in keep}, "delta": 1} for e in ev]
        for c in db.scalars(select(ManualCorrection).where(ManualCorrection.delivery_id == did)):
            rows.append({**{k: "" for k in ("delivery", "source", *keep)}, "delivery": d.delivery_code,
                         "source": f"manual {c.kind}", "id": c.id, "created_at": c.created_at, "direction": c.direction,
                         "status": "confirmed", "reasons": c.reason, "reviewed_by": c.operator, "delta": c.delta})
        name = re.sub(r"[^\w-]", "_", d.delivery_code)
    return _csv(f"delivery_{name}.csv", rows)


# ---------------------------------------------------------------- sessions
@app.post("/api/sessions")
def start_session(body: SessionIn):
    if runner.active:
        raise HTTPException(409, "Another session is already running")
    with Session.begin() as db:
        d, c = find(db, Delivery, body.delivery_id), find(db, Camera, body.camera_id)
        if d.status == "completed":
            raise HTTPException(409, "This delivery is already completed")
        if not c.layout:
            raise HTTPException(422, "Draw and save a counting line or zones first")
        s = CountingSession(delivery_id=d.id, camera_id=c.id, mode=d.operation, layout=c.layout, status="interrupted")
        db.add(s)
        db.flush()
        sid = s.id
    return _launch(sid)


def _launch(sid: int):
    try:
        runner.start(sid)
    except SourceError as e:
        raise HTTPException(503, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"session_id": sid}


@app.get("/api/sessions/interrupted")
def interrupted():
    with Session() as db:
        q = (select(CountingSession, Delivery.delivery_code, Camera.name).join(Delivery, Delivery.id == CountingSession.delivery_id)
             .join(Camera, Camera.id == CountingSession.camera_id)
             .where(CountingSession.status == "interrupted", Delivery.status == "open").order_by(CountingSession.id.desc()))
        return [{"id": s.id, "delivery_code": code, "camera": cam, "last_frame": s.last_frame, "started_at": s.started_at}
                for s, code, cam in db.execute(q) if not (runner.active and s.id == runner.session_id)]


@app.post("/api/sessions/{sid}/recover")
def recover_session(sid: int):
    with Session() as db:
        s = find(db, CountingSession, sid)
        if s.status != "interrupted" or db.get(Delivery, s.delivery_id).status != "open":
            raise HTTPException(409, "This session cannot be recovered")
    return _launch(sid)


@app.post("/api/display/{mode}")
def display(mode: Literal["clean", "details"]):
    cfg["display"]["details"] = mode == "details"
    return {"ok": True}


@app.post("/api/sessions/{sid}/swap")
def swap_session(sid: int):
    with Session() as db:
        if db.get(Delivery, find(db, CountingSession, sid).delivery_id).status != "open":
            raise HTTPException(409, "This delivery is already completed")
    runner.swap_sides(sid)
    return {"ok": True}


@app.post("/api/control/{action}")
def control(action: Literal["pause", "resume", "stop"]):
    if not runner.active:
        raise HTTPException(409, "No session is running")
    getattr(runner, action)()
    return {"ok": True}


# ---------------------------------------------------------------- live data
@app.get("/api/status")
def status():
    return runner.snapshot()


@app.get("/api/stream")
async def stream(request: Request):
    """Live picture as MJPEG: a browser can show it in a normal <img> tag."""
    async def frames():
        # Chrome shows a picture only after the next one arrives. The latest picture is
        # therefore repeated, or the view is black when a video is paused or finished.
        loop = asyncio.get_running_loop()
        seen, sent = -1, 0.0
        while not await request.is_disconnected():
            if runner.jpeg is not None and (runner.jpeg_seq != seen or loop.time() - sent >= 1):
                seen, data, sent = runner.jpeg_seq, runner.jpeg, loop.time()
                yield b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(data), data)
            await asyncio.sleep(0.01)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=f")


@app.websocket("/ws")
async def ws(sock: WebSocket):
    # Other websites open in the same browser must not read the feed.
    origin = sock.headers.get("origin", "")
    # With a password set, the app's own public address is fine too.
    own = os.environ.get("APP_PASSWORD") and urlsplit(origin).netloc == sock.headers.get("host")
    if origin and not own and not re.match(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$", origin):
        await sock.close(code=1008)
        return
    await sock.accept()
    try:
        while True:
            from fastapi.encoders import jsonable_encoder
            await sock.send_json(jsonable_encoder(await asyncio.to_thread(runner.snapshot)))
            await asyncio.sleep(0.4)
    except (WebSocketDisconnect, RuntimeError):
        pass


if (ROOT / "frontend" / "dist").exists():     # the built dashboard
    app.mount("/", StaticFiles(directory=ROOT / "frontend" / "dist", html=True))
