"""Authentication, sessions and rate limiting.

Local-first design: on first boot KAIRO creates an owner account and writes its API
key to data/bootstrap_key.txt with 0600 permissions. The key is shown once in the
console; the UI exchanges it for an HttpOnly session cookie. Programmatic clients can
send `Authorization: Bearer <key>` directly. Keys are stored only as SHA-256 hashes.
"""
from __future__ import annotations

import hmac
import os
import secrets
import threading
import time
from pathlib import Path

from fastapi import HTTPException, Request

from ..config import settings
from ..memory.store import store
from ..util import audit, get_logger, host_token

log = get_logger("kairo.api.auth")

COOKIE_NAME = "kairo_session"
_SESSIONS: dict[str, dict] = {}
_LOCK = threading.Lock()
SESSION_TTL = 60 * 60 * 24 * 14


def bootstrap_owner() -> str | None:
    """Create the owner account once. Returns the raw key only on creation."""
    key_file = settings.paths.data / "bootstrap_key.txt"
    if store.count_users() > 0:
        return None
    key = os.environ.get("KAIRO_API_KEY") or ("kairo_" + secrets.token_urlsafe(32))
    user = store.create_user("Vaishnav Gupta", key, role="owner")
    try:
        key_file.parent.mkdir(parents=True, exist_ok=True)
        key_file.write_text(
            "KAIRO 7.1 owner API key — keep private, never commit.\n"
            f"user_id: {user['id']}\nkey: {key}\n", encoding="utf-8")
        key_file.chmod(0o600)
    except OSError as e:
        log.warning("could not persist bootstrap key: %s", e)
    log.info("=" * 72)
    log.info("KAIRO owner account created. API key (shown once):")
    log.info("  %s", key)
    log.info("Saved to %s (mode 0600).", key_file)
    log.info("=" * 72)
    audit("auth.bootstrap", actor=user["id"], key_written=str(key_file))
    return key


def issue_session(user: dict) -> tuple[str, str]:
    token = host_token()
    with _LOCK:
        _SESSIONS[token] = {"user": user, "expires": time.time() + SESSION_TTL}
    return token, COOKIE_NAME


def _session_user(token: str) -> dict | None:
    with _LOCK:
        rec = _SESSIONS.get(token)
        if not rec:
            return None
        if rec["expires"] < time.time():
            _SESSIONS.pop(token, None)
            return None
        return rec["user"]


def current_user(request: Request) -> dict:
    """Resolve the caller. Raises 401 when authentication is required and absent."""
    key = ""
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        key = auth[7:].strip()
    elif request.headers.get("x-api-key"):
        key = request.headers["x-api-key"].strip()

    if key:
        # Accept both an API key and a session token: the session token is what the
        # browser client stores when cookies are unavailable (e.g. inside a
        # third-party preview iframe).
        user = _session_user(key) or store.user_by_key(key)
        if user:
            return user
        raise HTTPException(401, "invalid credential")

    token = request.cookies.get(COOKIE_NAME, "")
    if token:
        user = _session_user(token)
        if user:
            return user

    if not settings.security.require_auth:
        with store.conn() as c:
            row = c.execute("SELECT * FROM users LIMIT 1").fetchone()
        if row:
            return dict(row)
    raise HTTPException(401, "not authenticated")


def try_user(request: Request) -> dict | None:
    try:
        return current_user(request)
    except HTTPException:
        return None


def cookie_policy(request: Request) -> dict:
    """Cookie flags that actually work for this request.

    SameSite=None is required for the cookie to survive inside a cross-site iframe, and
    browsers only accept it together with Secure. SameSite=Lax remains the safe default
    for plain-http local use, where Secure cookies would be discarded.
    """
    forwarded = (request.headers.get("x-forwarded-proto", "") or "").split(",")[0].strip()
    https = forwarded == "https" or request.url.scheme == "https"
    if https:
        return {"samesite": "none", "secure": True}
    return {"samesite": "lax", "secure": False}


def logout(token: str) -> None:
    with _LOCK:
        _SESSIONS.pop(token, None)


# --------------------------------------------------------------- rate limiting
class RateLimiter:
    """Token bucket per identity, minute window."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._buckets: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, identity: str) -> tuple[bool, int]:
        now = time.time()
        with self._lock:
            stamps = [t for t in self._buckets.get(identity, []) if now - t < 60]
            if len(stamps) >= self.per_minute:
                self._buckets[identity] = stamps
                return False, 0
            stamps.append(now)
            self._buckets[identity] = stamps
            return True, self.per_minute - len(stamps)


limiter = RateLimiter(settings.limits.rate_limit_per_minute)


def check_rate(request: Request, identity: str) -> None:
    ok, remaining = limiter.allow(identity)
    if not ok:
        audit("security.rate_limited", actor=identity, path=str(request.url.path))
        raise HTTPException(429, "rate limit exceeded — slow down",
                            headers={"Retry-After": "60"})
