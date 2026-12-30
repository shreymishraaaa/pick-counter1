"""Server, database, evidence and recovery tests.

A stand-in detector finds a coloured rectangle in a generated video, so the
expected count is known exactly. This stand-in exists only in this test file.
"""
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.main as main
import backend.runner as runner_mod
from backend.totals import compute
from database.db import Session, engine
from database.models import Base, CountingSession
from detection.detector import Detections
from detection.sources import LiveSource, SourceError

LINE = {"type": "line", "line": [[.5, 0], [.5, 1]], "flip": True}


class RedBoxDetector:
    backend, device, delay = "test", "cpu", 0.0

    def __call__(self, frame):
        time.sleep(self.delay)
        ys, xs = np.where((frame[..., 2] > 150) & (frame[..., 1] < 90))
        if len(xs) < 50:
            return Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
        return Detections(np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], float), np.array([.9]), np.array([1]))


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    """A red box crosses left to right three times (75 frames each)."""
    p = tmp_path_factory.mktemp("v") / "three.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    for _ in range(3):
        for f in range(75):
            img = np.full((360, 640, 3), 60, np.uint8)
            if f < 60:
                x = 40 + f * 9
                cv2.rectangle(img, (x, 150), (x + 50, 190), (0, 0, 255), -1)
            w.write(img)
    w.release()
    return p


@pytest.fixture
def client(tmp_path, monkeypatch):
    assert engine.url.database == "bagcount_test"
    Base.metadata.drop_all(engine)
    main.runner = main.runner.__class__(main.cfg)
    main.runner.detector = RedBoxDetector()
    monkeypatch.setitem(main.cfg["evidence"], "dir", str(tmp_path))
    monkeypatch.setitem(main.cfg["video"], "file_realtime", False)
    monkeypatch.setattr(main, "UPLOADS", tmp_path / "up")
    with TestClient(main.app) as c:
        yield c


def setup(c, video, expected=5, op="unloading", code="D1"):
    cam = c.post("/api/upload", files={"file": ("three.mp4", video.read_bytes())}).json()
    assert c.put(f"/api/cameras/{cam['id']}/layout", json=LINE).status_code == 200
    d = c.post("/api/deliveries", json={"delivery_code": code, "expected": expected, "operation": op}).json()
    return cam["id"], d["id"]


def wait(c, cond, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        s = c.get("/api/status").json()
        if cond(s):
            return s
        time.sleep(.02)
    raise AssertionError(f"timeout: {s}")


def test_full_delivery(client, video):
    cam, did = setup(client, video)
    assert client.get(f"/api/cameras/{cam}/frame").headers["content-type"] == "image/jpeg"
    assert client.post("/api/sessions", json={"delivery_id": did, "camera_id": cam}).status_code == 200
    s = wait(client, lambda s: not s["active"])
    assert s["error"] is None and s["totals"]["unloaded"] == 3
    assert s["totals"]["remaining"] == 2 and s["totals"]["missing"] is None   # not a shortage yet
    d = client.get(f"/api/deliveries/{did}").json()
    assert sorted(v["kind"] for v in d["events"][0]["evidence"]) == ["clip", "image"]
    for v in d["events"][0]["evidence"]:
        assert len(client.get(f"/api/evidence/{v['id']}").content) > 1000
    done = client.post(f"/api/deliveries/{did}/complete").json()["totals"]
    assert (done["missing"], done["completion"], done["status"]) == (2, 60.0, "shortage")
    assert client.get(f"/api/deliveries/{did}").json()["alerts"][0]["kind"] == "shortage"
    assert client.get(f"/api/reports/deliveries/{did}.csv").text.count("camera") == 3
    assert "D1" in client.get("/api/reports/deliveries.csv").text
    assert client.post("/api/sessions", json={"delivery_id": did, "camera_id": cam}).status_code == 409


def test_crash_recovery_does_not_count_twice(client, video):
    cam, did = setup(client, video)
    main.runner.detector.delay = .02
    sid = client.post("/api/sessions", json={"delivery_id": did, "camera_id": cam}).json()["session_id"]
    wait(client, lambda s: s["totals"]["unloaded"] == 1)
    main.runner.stop()
    with Session.begin() as db:                 # what a crash leaves behind
        db.get(CountingSession, sid).status = "running"
    main.runner = runner_mod.Runner(main.cfg)   # the restarted server
    main.runner.detector = RedBoxDetector()
    main.runner.recover()
    assert [x["id"] for x in client.get("/api/sessions/interrupted").json()] == [sid]
    assert client.post(f"/api/sessions/{sid}/recover").status_code == 200
    assert wait(client, lambda s: not s["active"])["totals"]["unloaded"] == 3


def test_pause_resume(client, video):
    cam, did = setup(client, video)
    main.runner.detector.delay = .01
    client.post("/api/sessions", json={"delivery_id": did, "camera_id": cam})
    wait(client, lambda s: s["frame"] > 20)
    client.post("/api/control/pause")
    time.sleep(.2)
    a = client.get("/api/status").json()["frame"]
    time.sleep(.3)
    assert client.get("/api/status").json()["frame"] == a
    client.post("/api/control/resume")
    assert wait(client, lambda s: not s["active"])["totals"]["unloaded"] == 3


def test_corrections_and_reset_are_audited(client, video):
    _, did = setup(client, video, 500)
    url = f"/api/deliveries/{did}"
    fix = {"direction": "unloading", "delta": 480, "reason": "hand count", "operator": "Asha"}
    assert client.post(url + "/corrections", json=fix).json()["completion"] == 96.0
    assert client.post(url + "/corrections", json={**fix, "delta": -481}).status_code == 422
    assert client.post(url + "/reset", json={"confirm": False, "reason": "test", "operator": "A"}).status_code == 422
    assert client.post(url + "/reset", json={"confirm": True, "reason": "restart", "operator": "A"}).json()["unloaded"] == 0
    assert [c["kind"] for c in client.get(url).json()["corrections"]] == ["reset", "adjust"]


def test_pending_event_needs_review(client, video, monkeypatch):
    monkeypatch.setitem(main.cfg["counting"], "min_event_conf", .99)
    cam, did = setup(client, video)
    client.post("/api/sessions", json={"delivery_id": did, "camera_id": cam})
    s = wait(client, lambda s: not s["active"])
    assert (s["totals"]["unloaded"], s["totals"]["pending"]) == (0, 3)
    ids = [e["id"] for e in client.get(f"/api/deliveries/{did}").json()["events"]]
    client.post(f"/api/events/{ids[0]}/review", json={"approve": True, "operator": "A"})
    client.post(f"/api/events/{ids[1]}/review", json={"approve": False, "operator": "A"})
    t = client.get(f"/api/deliveries/{did}").json()["totals"]
    assert (t["unloaded"], t["pending"]) == (1, 1)
    assert client.post(f"/api/events/{ids[0]}/review", json={"approve": False, "operator": "A"}).status_code == 409


def test_bad_input(client, monkeypatch):
    monkeypatch.setattr(main, "_picture", lambda kind, uri: np.zeros((36, 64, 3), np.uint8))
    assert client.post("/api/upload", files={"file": ("x.txt", b"hi")}).status_code == 415
    assert client.post("/api/upload", files={"file": ("x.mp4", b"not a video")}).status_code == 422
    c = client.post("/api/cameras", json={"name": "c", "kind": "rtsp", "uri": "rtsp://bob:secret@127.0.0.1:1/x"}).json()
    assert "secret" not in str(c) and "secret" not in client.get("/api/cameras").text
    assert client.put(f"/api/cameras/{c['id']}/layout", json={"type": "line", "line": [[0, 0]]}).status_code == 422


def test_websocket_live_numbers(client):
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["state"] == "idle"


def test_expected_versus_actual():
    t = compute(500, "unloading", 0, 480, True)
    assert (t["missing"], t["completion"], t["status"]) == (20, 96.0, "shortage")
    assert compute(500, "unloading", 0, 480, False)["missing"] is None
    assert compute(500, "loading", 505, 0, True)["extra"] == 5
    assert compute(500, "unloading", 3, 503, True)["status"] == "matched"
    both = compute(10, "bidirectional", 6, 4, True)          # both ways add up, neither cancels the other
    assert (both["moved"], both["completion"], both["status"]) == (10, 100.0, "matched")
    assert compute(10, "bidirectional", 6, 0, False)["remaining"] == 4


def test_camera_disconnect_and_reconnect(monkeypatch):
    import detection.sources as S

    class Cam:
        opened = 0

        def __init__(self): Cam.opened += 1; self.n = 0
        def get(self, _): return 25.0
        def release(self): pass
        def read(self):
            time.sleep(.005); self.n += 1
            return (True, np.zeros((36, 64, 3), np.uint8)) if self.n < 10 or Cam.opened >= 3 else (False, None)

    def fake_open(kind, uri):
        if Cam.opened == 1:
            Cam.opened += 1
            raise SourceError("still down")
        return Cam()
    monkeypatch.setattr(S, "_open", fake_open)
    src = LiveSource("rtsp", "rtsp://x", {"max_width": 640, "reconnect_seconds": .05, "max_reconnects": 5})
    states, end = [], time.time() + 3
    while time.time() < end and not ("reconnecting" in states and states[-1] == "connected"):
        src.read(.02)
        states.append(src.status)
    src.close()
    assert "reconnecting" in states and states[-1] == "connected"


def test_wrong_side_still_counts_and_can_be_swapped(client, video):
    cam, did = setup(client, video, op="loading")
    sid = client.post("/api/sessions", json={"delivery_id": did, "camera_id": cam}).json()["session_id"]
    t = wait(client, lambda s: not s["active"])["totals"]
    assert (t["loaded"], t["unloaded"]) == (0, 3)
    assert client.post(f"/api/sessions/{sid}/swap").status_code == 200
    t = client.get(f"/api/deliveries/{did}").json()["totals"]
    assert (t["loaded"], t["unloaded"], t["remaining"]) == (3, 0, 2)
    assert client.get("/api/cameras").json()[0]["layout"]["flip"] is False


def test_swap_while_running_loses_nothing(client, video):
    cam, did = setup(client, video, op="loading")
    main.runner.detector.delay = .01
    sid = client.post("/api/sessions", json={"delivery_id": did, "camera_id": cam}).json()["session_id"]
    wait(client, lambda s: s["totals"]["unloaded"] == 1)
    client.post(f"/api/sessions/{sid}/swap")
    t = wait(client, lambda s: not s["active"])["totals"]
    assert (t["loaded"], t["unloaded"]) == (3, 0)


@pytest.mark.parametrize("ext,codec", [("mov", "avc1"), ("avi", "MJPG")])
def test_mov_and_avi_play_in_real_time(client, tmp_path, monkeypatch, ext, codec):
    monkeypatch.setitem(main.cfg["video"], "file_realtime", True)
    p = tmp_path / f"clip.{ext}"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*codec), 25, (640, 360))
    for f in range(50):
        img = np.full((360, 640, 3), 60, np.uint8)
        cv2.rectangle(img, (40 + f * 10, 150), (90 + f * 10, 190), (0, 0, 255), -1)
        w.write(img)
    w.release()
    cam = client.post("/api/upload", files={"file": (p.name, p.read_bytes())}).json()["id"]
    client.put(f"/api/cameras/{cam}/layout", json=LINE)
    did = client.post("/api/deliveries", json={"delivery_code": ext, "expected": 1, "operation": "unloading"}).json()["id"]
    t0 = time.time()
    client.post("/api/sessions", json={"delivery_id": did, "camera_id": cam})
    s = wait(client, lambda s: not s["active"])
    assert s["totals"]["unloaded"] == 1 and 1.8 < time.time() - t0 < 5


def test_same_delivery_id_can_be_used_again(client):
    new = lambda: client.post("/api/deliveries", json={"delivery_code": "3", "expected": 5, "operation": "loading"}).json()
    assert [new()["delivery_code"] for _ in range(3)] == ["3", "3 (2)", "3 (3)"]


def test_camera_is_checked_saved_once_and_removable(client, monkeypatch):
    seen = []
    monkeypatch.setattr(main, "_picture", lambda kind, uri: seen.append(uri))
    add = lambda **k: client.post("/api/cameras", json={"name": "Cam", "kind": "webcam", "uri": "0", **k})
    a, b = add().json(), add().json()
    assert a["id"] == b["id"] and a["layout"]["type"] == "line" and seen == ["0"]
    r = add(kind="stream", uri="https://www.youtube.com/shorts/abc")
    assert r.status_code == 422 and "web page" in r.json()["detail"]
    assert client.delete(f"/api/cameras/{a['id']}").status_code == 200 and client.get("/api/cameras").json() == []


def test_unreachable_camera_is_not_saved(client):
    r = client.post("/api/cameras", json={"name": "x", "kind": "rtsp", "uri": "rtsp://127.0.0.1:1/x"})
    assert r.status_code == 503 and client.get("/api/cameras").json() == []


def test_source_with_counts_is_kept(client, video):
    cam, did = setup(client, video)
    client.post("/api/sessions", json={"delivery_id": did, "camera_id": cam})
    wait(client, lambda s: not s["active"])
    assert client.delete(f"/api/cameras/{cam}").status_code == 409
