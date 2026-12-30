"""One shared password for the whole app, including video and live updates.

Off when APP_PASSWORD is not set, which is only allowed on your own computer.
"""
import base64
import hashlib
import hmac
import os
from http.cookies import CookieError, SimpleCookie
from urllib.parse import urlsplit

HEALTH = "/healthz"


class PasswordGate:
    def __init__(self, app, password: str | None = None):
        self.app = app
        self.password = os.environ.get("APP_PASSWORD", "") if password is None else password
        if os.environ.get("RENDER") and not self.password:
            raise RuntimeError("Set APP_PASSWORD: this app must not be public without a password")
        # Browsers do not all send the password with WebSockets, so a cookie does it.
        self.token = hmac.new(self.password.encode(), b"bag-counter", hashlib.sha256).hexdigest()

    def _allowed(self, headers) -> bool:
        try:
            c = SimpleCookie(headers.get("cookie", "")).get("bagcount")
        except CookieError:
            c = None
        if c and hmac.compare_digest(c.value.encode(), self.token.encode()):
            return True
        kind, _, data = headers.get("authorization", "").partition(" ")
        try:
            given = base64.b64decode(data).partition(b":")[2] if kind.lower() == "basic" else b""
        except ValueError:
            return False
        return hmac.compare_digest(given, self.password.encode())

    async def __call__(self, scope, receive, send):
        if not self.password or scope["type"] not in ("http", "websocket") or scope["path"] == HEALTH:
            return await self.app(scope, receive, send)
        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope["headers"]}
        web = scope["type"] == "http"
        if not self._allowed(headers):
            if web:
                await send({"type": "http.response.start", "status": 401, "headers": [
                    (b"www-authenticate", b'Basic realm="Bag counter"'), (b"content-type", b"text/plain")]})
                await send({"type": "http.response.body", "body": b"Password needed"})
            else:
                await send({"type": "websocket.close", "code": 1008})
            return
        # Another website must not be able to press buttons in this app.
        origin = headers.get("origin")
        if web and scope["method"] not in ("GET", "HEAD") and origin and urlsplit(origin).netloc != headers.get("host"):
            await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"text/plain")]})
            await send({"type": "http.response.body", "body": b"Request from another website refused"})
            return

        async def with_cookie(msg):
            if msg["type"] == "http.response.start":
                cookie = f"bagcount={self.token}; Path=/; HttpOnly; SameSite=Strict"
                cookie += "; Secure" if os.environ.get("RENDER") else ""
                msg = {**msg, "headers": [*msg.get("headers", []), (b"set-cookie", cookie.encode())]}
            await send(msg)
        await self.app(scope, receive, with_cookie if web else send)
