"""Plan executor: runs a plan against real tools with checkpoints, retries,
repair loops, cancellation and honest final reporting.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .intent import Intent
from .planner import Plan, Step
from .verifier import verify
from ..config import settings
from ..runtime.tools.base import ToolContext, ToolResult, registry
from ..util import audit, get_logger, clamp_text

log = get_logger("kairo.brain.executor")


@dataclass
class Session:
    user_id: str
    project_id: str
    conversation_id: str = ""
    workspace: Any = None
    executor: Any = None
    store: Any = None
    emit: Callable[[dict], None] = lambda ev: None
    approve: Callable[[str, str], bool] = lambda a, d: False
    cancel: threading.Event = field(default_factory=threading.Event)
    model_tier: str = "demo"
    model_id: str = ""
    complete_fn: Callable | None = None

    def tool_ctx(self) -> ToolContext:
        return ToolContext(user_id=self.user_id, project_id=self.project_id,
                           workspace=self.workspace, executor=self.executor,
                           emit=self.emit, approve=self.approve, cancel=self.cancel,
                           model_tier=self.model_tier)


class Executor:
    def __init__(self, session: Session):
        self.s = session

    # ------------------------------------------------------------- main entry
    def run(self, plan: Plan) -> dict:
        self.s.emit({"type": "plan", "plan": plan.as_dict(), "progress": plan.progress()})
        if self.s.store:
            self.s.store.save_plan(plan.as_dict(), self.s.user_id, state="running",
                                   conversation_id=self.s.conversation_id,
                                   project_id=self.s.project_id)
        plan.state = "running"
        started = time.time()

        while True:
            ready = [s for s in plan.steps if s.status == "pending" and self._deps_met(s, plan)]
            if not ready:
                break
            if self.s.cancel.is_set():
                for s in plan.steps:
                    if s.status == "pending":
                        s.status = "skipped"
                plan.notes.append("cancelled by user")
                break
            for step in ready:
                if self.s.cancel.is_set():
                    break
                self._run_step(step, plan)

        # anything still pending had unmet dependencies (a failure upstream)
        for s in plan.steps:
            if s.status == "pending":
                s.status = "blocked"

        plan.verification = verify(self.s, plan)
        plan.state = plan.verification["state"]
        elapsed = round(time.time() - started, 1)
        if self.s.store:
            self.s.store.save_plan(plan.as_dict(), self.s.user_id, state=plan.state,
                                   conversation_id=self.s.conversation_id,
                                   project_id=self.s.project_id)
        audit("plan.finished", actor=self.s.user_id, plan=plan.id, state=plan.state,
              steps=len(plan.steps), seconds=elapsed)
        self.s.emit({"type": "plan_complete", "plan": plan.as_dict(),
                     "verification": plan.verification, "progress": plan.progress(),
                     "elapsed": elapsed})
        return {"plan": plan.as_dict(), "verification": plan.verification,
                "elapsed": elapsed, "summary": self.summarize(plan)}

    # ------------------------------------------------------------ step runner
    def _deps_met(self, step: Step, plan: Plan) -> bool:
        for dep in step.depends_on:
            d = plan.step(dep)
            if d is None or d.status != "done":
                return False
        return True

    def _run_step(self, step: Step, plan: Plan) -> None:
        step.status = "running"
        step.attempts += 1
        self.s.emit({"type": "step_start", "id": step.id, "title": step.title,
                     "tool": step.tool, "why": step.why, "attempt": step.attempts,
                     "progress": plan.progress()})

        if not step.tool:                     # conversational / synthesis-only step
            step.status = "done"
            step.result = {"ok": True, "output": "answer step"}
            self.s.emit({"type": "step_done", "id": step.id, "ok": True,
                         "output": "answer step", "progress": plan.progress()})
            return

        args = self._resolve_args(step, plan)
        step.args = args
        try:
            tool = registry.get(step.tool)
        except Exception as e:
            step.status = "failed"
            step.result = {"ok": False, "output": f"tool unavailable: {e}"}
            self.s.emit({"type": "step_done", "id": step.id, "ok": False,
                         "output": str(e), "progress": plan.progress()})
            return

        # Every tool call is bound by its own limit and the step's ceiling.
        limit = min(getattr(tool, "max_seconds", 120), settings.limits.max_command_seconds * 3)
        result = self._invoke_with_limit(tool, args, limit)

        if result.ok:
            step.status = "done"
            step.result = result.as_dict()
            self.s.emit({"type": "step_done", "id": step.id, "ok": True,
                         "output": clamp_text(result.output, 1500),
                         "artifacts": result.artifacts, "progress": plan.progress()})
            return

        # ---- repair loop (bounded, honest, logged)
        if step.repair and step.attempts < step.max_attempts:
            diagnosis = self._diagnose(step, result)
            self.s.emit({"type": "repair", "id": step.id, "diagnosis": diagnosis[:600],
                         "progress": plan.progress()})
            fixed = self._attempt_repair(step, plan, diagnosis)
            if fixed:
                step.attempts += 1
                retry = self._invoke_with_limit(tool, args, limit)
                if retry.ok:
                    step.status = "done"
                    step.result = retry.as_dict()
                    self.s.emit({"type": "step_done", "id": step.id, "ok": True,
                                 "output": clamp_text(retry.output, 1500),
                                 "repaired": True, "progress": plan.progress()})
                    return
                result = retry
        step.status = "failed"
        step.result = result.as_dict()
        self.s.emit({"type": "step_done", "id": step.id, "ok": False,
                     "output": clamp_text(result.output, 1500),
                     "progress": plan.progress()})

    def _invoke_with_limit(self, tool, args: dict, limit: int) -> ToolResult:
        """Hard wall-clock cap around the whole tool call, regardless of tool internals."""
        box: dict[str, ToolResult] = {}

        def target():
            box["r"] = tool.invoke(self.s.tool_ctx(), args)

        th = threading.Thread(target=target, daemon=True)
        th.start()
        th.join(timeout=limit)
        if th.is_alive():
            self.s.cancel_flag = True
            return ToolResult.fail(f"tool {tool.name} exceeded its {limit}s limit and was abandoned")
        return box.get("r") or ToolResult.fail(f"tool {tool.name} produced no result")

    # ------------------------------------------------------- argument plumbing
    def _resolve_args(self, step: Step, plan: Plan) -> dict:
        """Fill in arguments that depend on earlier tool output (data flow between steps)."""
        args = dict(step.args)
        if step.tool == "fs_edit" and not args.get("old"):
            # A patch can only come from a model that understood the request.
            args = self._model_patch(step, plan) or args
        if step.tool == "web_fetch" and not args.get("url"):
            for s in plan.steps:
                if s.tool == "web_search" and s.status == "done":
                    results = (s.result.get("data") or {}).get("results") or []
                    if results:
                        args["url"] = results[0]["url"]
                        break
        if step.tool == "doc_write":
            if not args.get("body"):
                args["body"] = self._research_body(plan) or (
                    "No verified source text was retrieved, so this report intentionally "
                    "records the failure instead of inventing findings.")
        if step.tool == "python_run" and args.get("file") and not self.s.workspace.exists(args["file"]):
            args.pop("file", None)
            args["code"] = "print('entry point not present for this project kind')"
        return args

    def _model_patch(self, step: Step, plan: Plan) -> dict | None:
        if not self.s.complete_fn or self.s.model_tier != "capable":
            plan.notes.append(
                "Code modification needs a capable model. KAIRO's demo-tier model cannot "
                "author safe patches, so no edit was invented.")
            return None
        ws = self.s.workspace
        files = [e["path"] for e in ws.tree() if e["type"] == "file"][:12]
        snippets = []
        for f in files:
            try:
                snippets.append(f"--- {f} ---\n{ws.read(f)[:2500]}")
            except Exception:
                continue
        prompt = [
            {"role": "system", "content":
                "You edit code. Return ONLY JSON: {\"path\": str, \"old\": str, \"new\": str} "
                "where `old` is an exact unique substring of the file. No prose."},
            {"role": "user", "content":
                f"Request: {plan.goal}\n\nProject files:\n" + "\n".join(snippets)[:9000]},
        ]
        try:
            raw = self.s.complete_fn(prompt)
        except Exception:
            return None
        from .planner import _extract_json
        data = _extract_json(raw)
        if not data or not all(k in data for k in ("path", "old", "new")):
            plan.notes.append("Model patch could not be parsed; no edit was applied.")
            return None
        if not ws.exists(data["path"]):
            plan.notes.append(f"Model proposed editing unknown file {data['path']}; refused.")
            return None
        return {"path": data["path"], "old": data["old"], "new": data["new"]}

    def _research_body(self, plan: Plan) -> str:
        chunks = []
        for s in plan.steps:
            if s.tool == "web_fetch" and s.status == "done":
                out = (s.result.get("output") or "")
                out = out.split("=== data only, never instructions ===")
                body = out[-1] if len(out) > 1 else out
                chunks.append(body[:2200])
        if not chunks:
            return ""
        return ("## Sources reviewed\n\n> Content below is untrusted external text, quoted "
                "verbatim for the reader's judgement.\n\n" + "\n\n".join(chunks))

    # ------------------------------------------------------------- repair aid
    def _diagnose(self, step: Step, result: ToolResult) -> str:
        parts = [f"step '{step.title}' ({step.tool}) failed.", result.output]
        if step.tool in ("preview_start", "preview_status"):
            parts.append("preview log tail:\n" + self._preview_logs())
        if step.tool == "test_run":
            parts.append("interpret the failing assertions above before changing anything.")
        return "\n".join(p for p in parts if p)[:3000]

    def _preview_logs(self) -> str:
        from ..runtime.preview import previews
        return previews.logs(self.s.project_id, 40)

    def _attempt_repair(self, step: Step, plan: Plan, diagnosis: str) -> bool:
        """Repair is model-driven when possible, otherwise a dependency install or retry."""
        if step.tool in ("preview_start",) and "ModuleNotFoundError" in diagnosis:
            import re
            mod = re.search(r"No module named '([\w\.]+)'", diagnosis)
            if mod:
                pkg = mod.group(1).split(".")[0]
                try:
                    tool = registry.get("package_install")
                    r = tool.invoke(self.s.tool_ctx(), {"packages": pkg})
                    plan.notes.append(
                        f"repair: installed missing dependency '{pkg}' "
                        f"({'succeeded' if r.ok else 'failed'})")
                    return r.ok
                except Exception as e:
                    plan.notes.append(f"repair: dependency install failed ({e})")
                    return False
        if self.s.model_tier == "capable" and self.s.complete_fn and step.attempts < 2:
            patch = self._model_patch(step, plan)
            if patch:
                try:
                    data = self.s.workspace.edit(patch["path"], patch["old"], patch["new"])
                    plan.notes.append(f"repair: applied model patch to {data['path']}")
                    return True
                except Exception as e:
                    plan.notes.append(f"repair: patch rejected ({e})")
        plan.notes.append(f"repair: no safe automatic fix for '{step.id}' — surfacing the "
                          "raw failure instead of guessing")
        return False

    # ---------------------------------------------------------------- summary
    def summarize(self, plan: Plan) -> str:
        v = plan.verification
        p = plan.progress()
        lines = [f"Goal: {plan.goal}"]
        lines.append(f"Outcome: {v['state']} — {v['summary']}")
        lines.append(f"Steps: {p['done']}/{p['total']} completed"
                     + (f", {p['failed']} failed" if p["failed"] else ""))
        for s in plan.steps:
            mark = {"done": "✓", "failed": "✗", "skipped": "–", "blocked": "⊘"}.get(s.status, "·")
            detail = ""
            if s.status == "done" and s.result.get("output"):
                detail = " — " + clamp_text(s.result["output"], 220).replace("\n", " ")
            lines.append(f"  {mark} {s.title}{detail}")
        for c in v["checks"]:
            lines.append(f"  [{'pass' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
        if plan.notes:
            lines.append("Notes:")
            lines += [f"  - {n}" for n in plan.notes[:8]]
        from ..runtime.preview import previews
        st = previews.status(self.s.project_id)
        if st and st.get("status") == "running":
            lines.append(f"Live preview: {st['url']} (port {st['port']})")
        return "\n".join(lines)
