"""Shared helpers: IDs, safe JSON, redaction, structured logging, audit trail."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import settings

# ---------------------------------------------------------------- identifiers
def new_id(prefix: str = "") -> str:
    core = uuid.uuid4().hex[:16]
    return f"{prefix}{core}" if prefix else core


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def short_hash(text: str, n: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:n]


# ------------------------------------------------------------------- logging
_LOG_CONFIGURED = False

SECRET_PATTERNS = [
    re.compile(r"(sk-[A-Za-z0-9]{16,})"),
    re.compile(r"(gh[pousr]_[A-Za-z0-9]{20,})"),
    re.compile(r"(?i)(api[_-]?key\"?\s*[:=]\s*\")([^\"\s]{8,})"),
    re.compile(r"(?i)(authorization:\s*bearer\s+)(\S+)"),
    re.compile(r"(?i)(password\"?\s*[:=]\s*\")([^\"\s]{4,})"),
]


def redact(text: str) -> str:
    """Strip credential-shaped strings before anything is logged or stored."""
    if not text:
        return text
    out = text
    for pat in SECRET_PATTERNS:
        if pat.groups >= 2 and pat.pattern.lower().startswith(("(?i)(api", "(?i)(author", "(?i)(pass")):
            out = pat.sub(lambda m: m.group(1) + "***REDACTED***", out)
        else:
            out = pat.sub("***REDACTED***", out)
    return out


def get_logger(name: str = "kairo") -> logging.Logger:
    global _LOG_CONFIGURED
    if not _LOG_CONFIGURED:
        settings.paths.ensure()
        root = logging.getLogger("kairo")
        root.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                                "%H:%M:%S")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)
        try:
            fh = logging.FileHandler(settings.paths.logs / "kairo.log")
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError:
            pass
        _LOG_CONFIGURED = True
    return logging.getLogger(name)


log = get_logger("kairo.util")


# --------------------------------------------------------------------- audit
def audit(event: str, actor: str = "system", **fields: Any) -> None:
    """Append-only JSONL audit trail. Never contains raw secrets."""
    settings.paths.ensure()
    record = {"ts": now_iso(), "event": event, "actor": actor, **_scrub(fields)}
    path = settings.paths.logs / "audit.jsonl"
    try:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except OSError:
        log.warning("audit write failed for %s", event)


def _scrub(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: ("***REDACTED***" if _sensitive_key(k) else _scrub(v))
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(v) for v in obj]
    return obj


def _sensitive_key(key: str) -> bool:
    k = key.lower()
    return any(t in k for t in ("password", "secret", "api_key", "apikey",
                                "token", "authorization", "private_key"))


# ---------------------------------------------------------------------- misc
def clamp_text(text: str, limit: int | None = None) -> str:
    limit = limit or settings.limits.max_tool_output_chars
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head - 60
    return f"{text[:head]}\n\n... [{len(text) - limit} chars elided by KAIRO] ...\n\n{text[-tail:] if tail > 0 else ''}"


def safe_relpath(base: Path, candidate: str) -> Path:
    """Resolve `candidate` strictly inside `base`; raise on traversal attempts."""
    base = base.resolve()
    target = (base / candidate).resolve() if not os.path.isabs(candidate) else Path(candidate).resolve()
    if target != base and base not in target.parents:
        raise PermissionError(f"path escapes workspace: {candidate!r}")
    return target


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} TB"


def iso_age_seconds(iso_ts: str) -> float:
    try:
        then = datetime.fromisoformat(iso_ts)
        return max(0.0, time.time() - then.timestamp())
    except Exception:
        return 1e9


def host_token() -> str:
    return secrets.token_urlsafe(32)
