"""Minimal demo auth: users from DEMO_USERS env, HMAC-SHA256 signed bearer tokens with expiry."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _sign(payload: str, secret: str) -> str:
    return _b64(hmac.new(secret.encode("utf-8"), payload.encode("ascii"), hashlib.sha256).digest())


def check_credentials(users: dict[str, str], username: str, password: str) -> bool:
    expected = users.get(username)
    # Always run a comparison so unknown users take the same path as wrong passwords.
    ok = hmac.compare_digest(password.encode("utf-8"), (expected or "\x00invalid").encode("utf-8"))
    return expected is not None and ok


def issue_token(username: str, secret: str, ttl: int) -> tuple[str, int]:
    exp = int(time.time()) + int(ttl)
    payload = _b64(json.dumps({"sub": username, "exp": exp}, separators=(",", ":")).encode("utf-8"))
    return f"{payload}.{_sign(payload, secret)}", exp


def verify_token(token: str, secret: str) -> str | None:
    """Returns the username for a valid, unexpired token, else None."""
    if not token or not secret:
        return None
    try:
        payload, sig = token.split(".")
        if not hmac.compare_digest(sig.encode("ascii"), _sign(payload, secret).encode("ascii")):
            return None
        data = json.loads(_unb64(payload))
    except (ValueError, UnicodeError):
        return None
    if not isinstance(data, dict) or int(data.get("exp", 0)) < time.time():
        return None
    sub = data.get("sub")
    return sub if isinstance(sub, str) and sub else None
