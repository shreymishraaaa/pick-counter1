"""The password gate in front of the whole app. Needs no database."""
import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.auth import PasswordGate


@pytest.fixture
def client():
    app = FastAPI()
    app.get("/healthz")(lambda: {"ok": True})
    app.get("/api/x")(lambda: {"ok": True})
    app.post("/api/x")(lambda: {"ok": True})

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        await sock.send_json({"ok": True})
    app.add_middleware(PasswordGate, password="pässword")
    return TestClient(app)


def test_password_needed_except_for_health(client):
    assert client.get("/healthz").status_code == 200
    assert client.get("/api/x").status_code == 401
    assert client.get("/api/x", auth=("me", "wrong")).status_code == 401
    assert client.get("/api/x", headers={"Authorization": "Basic %%%"}).status_code == 401
    assert client.get("/api/x", auth=("me", "pässword")).status_code == 200


def test_websocket_uses_the_cookie(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws") as ws:
            ws.receive_json()
    client.get("/api/x", auth=("me", "pässword"))
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json() == {"ok": True}


def test_other_websites_cannot_press_buttons(client):
    me = ("me", "pässword")
    assert client.post("/api/x", auth=me, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/x", auth=me, headers={"Origin": "http://testserver"}).status_code == 200


def test_refuses_to_be_public_without_password(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    with pytest.raises(RuntimeError):
        PasswordGate(None, password="")
