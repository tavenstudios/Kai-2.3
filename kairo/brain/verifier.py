"""Completion verification.

KAIRO refuses to report "done" on the strength of having *attempted* something.
Each check inspects the filesystem, a process table or a tool result.
"""
from __future__ import annotations

import json
from typing import Any

from ..runtime.preview import previews
from ..runtime.tools.project import read_meta


def _check(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail}


def verify(session: Any, plan: Any) -> dict:
    ws = session.workspace
    checks: list[dict] = []
    kind = plan.intent.kind

    executed = [s for s in plan.steps if s.status in ("done", "failed")]
    failures = [s for s in plan.steps if s.status == "failed"]
    checks.append(_check("steps executed", len(executed) > 0,
                         f"{len(executed)}/{len(plan.steps)} steps ran"))

    if kind in ("build_project", "modify_code", "analyze_data"):
        meta = read_meta(ws)
        files = [e for e in ws.tree() if e["type"] == "file"]
        meaningful = [f for f in files if not f["path"].startswith(".venv")
                      and not f["path"].endswith((".bak", ".pyc"))
                      and f.get("size", 0) > 0]
        checks.append(_check("artifacts exist", len(meaningful) >= 1,
                             f"{len(meaningful)} non-empty project files"))
        if meta.get("preview"):
            st = previews.status(session.project_id)
            running = bool(st and st.get("status") == "running")
            checks.append(_check("preview live", running,
                                 f"port {st['port']} running" if running
                                 else (st or {}).get("error", "no preview process")))
        test_steps = [s for s in plan.steps if s.tool == "test_run"]
        if test_steps:
            ok = any(s.result.get("ok") for s in test_steps)
            checks.append(_check("tests passed", ok,
                                 "test run exit 0" if ok else "tests failed or never ran"))

    if kind == "research":
        report = next((e for e in ws.tree() if e["path"].endswith(("report.md", ".md"))
                       and e.get("size", 0) > 200), None)
        checks.append(_check("report written", bool(report),
                             f"{report['path']} ({report.get('size')} bytes)" if report
                             else "no substantive markdown artifact found"))

    if kind in ("run_command", "evaluate", "train_model"):
        ok = any(s.status == "done" and s.result.get("ok") for s in plan.steps)
        checks.append(_check("execution succeeded", ok,
                             "at least one command exited 0" if ok else "all executions failed"))

    if kind == "chat":
        checks.append(_check("answer produced", True, "conversational turn"))

    checks.append(_check("no failed steps", not failures,
                         ", ".join(s.id for s in failures) if failures else "none"))

    critical = [c for c in checks if c["name"] not in ("no failed steps",)]
    hard_ok = all(c["ok"] for c in critical)
    soft_ok = hard_ok and not failures
    if soft_ok:
        state, summary = "completed", "All verification checks passed."
    elif hard_ok:
        state, summary = "completed_with_issues", (
            "Core artifacts verified, but some steps reported failures — see step details.")
    else:
        state, summary = "incomplete", (
            "KAIRO could not verify the deliverable, so it is NOT reporting success.")
    return {"ok": hard_ok, "state": state, "summary": summary, "checks": checks,
            "verified_at": None}


def render_verification(v: dict) -> str:
    lines = [f"verification: {v['state']} — {v['summary']}"]
    for c in v["checks"]:
        lines.append(f"  [{'pass' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    return "\n".join(lines)
