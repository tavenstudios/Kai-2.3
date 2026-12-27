"""Human-approval broker for consequential actions.

A tool that needs approval blocks until a human decides (or the request times out,
in which case it is DENIED — never silently allowed). The pending request is
visible in the UI's activity feed with the exact action and detail.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from ..util import audit, get_logger, new_id, now_iso

log = get_logger("kairo.brain.approvals")


@dataclass
class ApprovalRequest:
    id: str
    action: str
    detail: str
    user_id: str
    project_id: str
    created_at: float = field(default_factory=time.time)
    decision: str = "pending"          # pending | approved | denied | expired
    decided_at: float | None = None
    _event: threading.Event = field(default_factory=threading.Event)

    def public(self) -> dict:
        return {"id": self.id, "action": self.action, "detail": self.detail,
                "user_id": self.user_id, "project_id": self.project_id,
                "decision": self.decision, "age": round(time.time() - self.created_at, 1),
                "created_at": now_iso()}


class ApprovalBroker:
    def __init__(self, timeout: float = 180.0):
        self.timeout = timeout
        self._pending: dict[str, ApprovalRequest] = {}
        self._lock = threading.Lock()

    def request(self, action: str, detail: str, user_id: str = "", project_id: str = "",
                emit=None) -> bool:
        req = ApprovalRequest(id=new_id("apr_"), action=action, detail=detail,
                              user_id=user_id, project_id=project_id)
        with self._lock:
            self._pending[req.id] = req
        audit("approval.requested", actor=user_id or "agent", action=action, detail=detail,
              request_id=req.id)
        if emit:
            emit({"type": "approval_required", **req.public()})
        log.info("approval requested: %s (%s)", action, req.id)
        got = req._event.wait(timeout=self.timeout)
        with self._lock:
            if not got and req.decision == "pending":
                req.decision = "expired"
            self._pending.pop(req.id, None)
        approved = req.decision == "approved"
        audit("approval.resolved", actor=user_id or "agent", action=action,
              decision=req.decision, request_id=req.id)
        return approved

    def resolve(self, request_id: str, approved: bool) -> bool:
        with self._lock:
            req = self._pending.get(request_id)
        if not req:
            return False
        req.decision = "approved" if approved else "denied"
        req.decided_at = time.time()
        req._event.set()
        return True

    def pending(self) -> list[dict]:
        with self._lock:
            return [r.public() for r in self._pending.values()]


broker = ApprovalBroker()
