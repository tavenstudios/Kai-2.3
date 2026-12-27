"""Planner: turns an intent into a dependency-aware, verifiable execution plan.

Two planners share one output contract (`Plan`):
  * `heuristic_plan` — deterministic recipes. Always available, fully testable.
  * `model_plan`     — asks an attached capable model for a JSON plan, validates it
                       strictly and falls back to the heuristic plan on any defect.
KAIRO never claims a plan is model-reasoned when it came from the recipe layer:
`Plan.source` records the provenance and the UI surfaces it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .intent import Intent
from ..runtime.tools.base import registry
from ..util import new_id

STEP_STATUSES = ("pending", "running", "done", "failed", "skipped", "blocked")


@dataclass
class Step:
    id: str
    title: str
    tool: str = ""
    args: dict = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    status: str = "pending"
    attempts: int = 0
    max_attempts: int = 2
    repair: bool = True          # may enter a repair loop on failure
    why: str = ""
    result: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "tool": self.tool, "args": self.args,
                "depends_on": self.depends_on, "status": self.status,
                "attempts": self.attempts, "why": self.why,
                "ok": self.result.get("ok"), "output": self.result.get("output", "")[:1200]}


@dataclass
class Plan:
    goal: str
    intent: Intent
    steps: list[Step]
    source: str = "heuristic"          # heuristic | model
    id: str = field(default_factory=lambda: new_id("plan_"))
    verification: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    state: str = "planned"

    def step(self, sid: str) -> Step | None:
        return next((s for s in self.steps if s.id == sid), None)

    def as_dict(self) -> dict:
        return {"id": self.id, "goal": self.goal, "source": self.source, "state": self.state,
                "intent": self.intent.as_dict(), "verification": self.verification,
                "notes": self.notes,
                "steps": [s.as_dict() for s in self.steps]}

    def progress(self) -> dict:
        total = len(self.steps)
        done = sum(1 for s in self.steps if s.status == "done")
        failed = sum(1 for s in self.steps if s.status == "failed")
        return {"total": total, "done": done, "failed": failed,
                "percent": round(100 * done / total) if total else 0}


# --------------------------------------------------------------- recipes
def heuristic_plan(intent: Intent, context: dict | None = None) -> Plan:
    """Deterministic recipes per intent. Every step maps to a registered tool."""
    context = context or {}
    steps: list[Step] = []
    kind = intent.kind
    title = intent.title or (context.get("project_title") or "KAIRO Project")
    brief = intent.goal

    if kind == "build_project":
        steps += [
            Step("scaffold", f"Create the {intent.project_kind} project '{title}'",
                 "project_scaffold",
                 {"kind": intent.project_kind, "title": title, "brief": brief},
                 why="A working skeleton first, then verified behaviour."),
            Step("inspect", "Inspect the generated project structure",
                 "project_inspect", {}, depends_on=["scaffold"],
                 why="Know exactly what exists before testing claims."),
            Step("test", "Execute the project's own tests",
                 "test_run", {}, depends_on=["inspect"],
                 why="Tests are the evidence that the artifact works."),
            Step("run_artifact", "Execute the application entry point",
                 "python_run", _run_args_for(intent.project_kind),
                 depends_on=["test"], repair=False,
                 why="Confirms the code runs outside the test harness."),
            Step("preview", "Start the live preview server",
                 "preview_start", {}, depends_on=["run_artifact"],
                 why="A real server on a real port, not a screenshot."),
            Step("verify", "Verify the running application actually serves pages",
                 "preview_status", {}, depends_on=["preview"],
                 why="Status is only 'running' once the port answers."),
        ]
        if intent.project_kind in ("python_cli",):
            steps = [s for s in steps if s.id not in ("preview", "verify")]
            steps.append(Step("verify", "Confirm the CLI produced real output",
                              "project_inspect", {}, depends_on=["test"],
                              why="CLI deliverables are verified by execution output."))
    elif kind == "modify_code":
        steps += [
            Step("inspect", "Inspect the current project and its stack",
                 "project_inspect", {}, why="Never rewrite what you have not read."),
            Step("locate", "Locate the code that needs to change",
                 "fs_search", {"pattern": _search_pattern(intent)},
                 depends_on=["inspect"], repair=False,
                 why="Find the exact lines before editing."),
            Step("test_before", "Capture the current test baseline",
                 "test_run", {}, depends_on=["locate"], repair=False,
                 why="Know whether it was already broken before blaming the change."),
            Step("modify", "Apply the change", "fs_edit", {},
                 depends_on=["test_before"],
                 why="Surgical edit, with automatic backup of the previous file."),
            Step("test_after", "Re-run tests after the change",
                 "test_run", {}, depends_on=["modify"],
                 why="Verify the edit did not regress behaviour."),
            Step("preview", "Restart the preview with the new code",
                 "preview_start", {}, depends_on=["test_after"], repair=False,
                 why="Show the actual result."),
            Step("verify", "Verify the preview is serving",
                 "preview_status", {}, depends_on=["preview"], repair=False),
        ]
    elif kind == "research":
        query = _research_query(intent.goal)
        urls = re.findall(r"https?://\S+", intent.goal)
        if urls:
            steps.append(Step("fetch", f"Fetch {urls[0]}", "web_fetch", {"url": urls[0]},
                              why="Primary source first."))
        else:
            steps.append(Step("search", f"Search for: {query}", "web_search",
                              {"query": query}, why="Gather candidate sources."))
            steps.append(Step("fetch", "Read the most relevant source", "web_fetch",
                              {"url": ""}, depends_on=["search"],
                              why="Search snippets are not evidence; the page is."))
        steps += [
            Step("report", "Write the findings as a structured report",
                 "doc_write", {"path": "research_report.md", "title": f"Research: {query}",
                               "body": "", "format": "md"}, depends_on=[s.id for s in steps][-1:],
                 why="Deliver an artifact, not chat prose."),
            Step("preview", "Serve the report in the preview", "preview_start", {},
                 depends_on=["report"], repair=False),
        ]
    elif kind == "analyze_data":
        steps += [
            Step("inspect", "Inspect available data files", "project_inspect", {},
                 why="Confirm what data actually exists."),
            Step("analyze", "Run the analysis and produce a report artifact",
                 "python_run", {"file": "analyze.py"}, depends_on=["inspect"]),
            Step("report", "Write a summary document", "doc_write",
                 {"path": "analysis_summary.md", "title": f"Analysis: {title}",
                  "body": "", "format": "md"}, depends_on=["analyze"]),
            Step("preview", "Serve the report", "preview_start", {},
                 depends_on=["report"], repair=False),
        ]
    elif kind == "preview_control":
        stopping = bool(re.search(r"\b(stop|kill|shut)\b", intent.goal, re.I))
        steps.append(Step(
            "preview", "Stop the running preview" if stopping else "Start the live preview",
            "preview_stop" if stopping else "preview_start", {},
            why="The user asked for direct control of the running application."))
        steps.append(Step("verify", "Confirm the preview state", "preview_status", {},
                          depends_on=["preview"], repair=False))
    elif kind == "run_tests":
        steps.append(Step("tests", "Run the project's test suite", "test_run", {},
                          why="The user asked for the tests, so execute them."))
        steps.append(Step("verify", "Report the real test outcome", "project_inspect", {},
                          depends_on=["tests"], repair=False))
    elif kind == "inspect_code":
        target = intent.targets[0] if intent.targets else ""
        steps.append(Step("inspect", "Inspect the project structure", "project_inspect", {},
                          why="Establish context before reading a specific file."))
        if target:
            steps.append(Step("read", f"Read {target}", "fs_read", {"path": target},
                              depends_on=["inspect"],
                              why="Read the actual file rather than guessing its contents."))
    elif kind in ("run_command", "evaluate"):
        cmd = _shell_from(intent.goal)
        steps.append(Step("execute", f"Execute: {cmd}", "shell_run", {"command": cmd},
                          why="The user asked for execution, so execute it."))
        steps.append(Step("verify", "Confirm the command's real result",
                          "project_inspect", {}, depends_on=["execute"], repair=False))
    elif kind == "train_model":
        steps += [
            Step("dataset", "Validate the training dataset", "python_run",
                 {"code": _DATASET_CHECK}, why="Refuse to train on unvalidated data."),
            Step("train", "Run the training job", "shell_run",
                 {"command": "python -m kairo.lab.train --preset nano-1 --steps 120",
                  "timeout": 600}, depends_on=["dataset"],
                 why="A real optimisation loop with logged loss."),
            Step("evaluate", "Evaluate the resulting checkpoint", "shell_run",
                 {"command": "python -m kairo.lab.eval --suite core --model kairo-nano-1",
                  "timeout": 300}, depends_on=["train"],
                 why="Numbers before claims."),
        ]
    else:  # memory / explain / chat  -> no tool plan; the answer is the deliverable
        steps.append(Step("answer", "Answer from context and verified memory",
                          "", {}, repair=False,
                          why="No side effects are needed for a question."))
    return Plan(goal=intent.goal, intent=intent, steps=steps)


def _run_args_for(project_kind: str) -> dict:
    """How to genuinely execute each stack. Browser projects are executed by the
    preview server step, not by the Python interpreter."""
    return {
        "python_cli": {"file": "main.py", "args": "--demo"},
        "data_report": {"file": "analyze.py"},
        "fastapi_service": {"code": "import app; print('app module imports OK:', app.app.title)"},
        "static_web": {"code": "print('static bundle served by the preview step')"},
        "html5_game": {"code": "print('canvas build served by the preview step')"},
    }.get(project_kind, {"code": "print('no python entry point for this stack')"})


def _search_pattern(intent: Intent) -> str:
    if intent.targets:
        return intent.targets[0]
    words = [w for w in re.findall(r"[A-Za-z_]{4,}", intent.goal)][:3]
    return "|".join(words) if words else "def "


def _research_query(goal: str) -> str:
    q = re.sub(r"^\s*(please\s+)?(research|investigate|find out about|look up|compare)\b", "",
               goal, flags=re.I).strip(" ?.!:")
    return q[:160] or goal[:160]


def _shell_from(goal: str) -> str:
    m = re.search(r"`([^`]+)`", goal)
    if m:
        return m.group(1)
    m = re.search(r"(?:run|execute)\s+(.+)$", goal, re.I)
    return (m.group(1) if m else goal).strip(" .")[:300]


_DATASET_CHECK = '''
import json, pathlib
p = pathlib.Path("data/train.txt")
if not p.exists():
    print("no dataset at data/train.txt — refusing to train"); raise SystemExit(1)
lines = [l for l in p.read_text().splitlines() if l.strip()]
dupes = len(lines) - len(set(lines))
print(json.dumps({"lines": len(lines), "unique": len(set(lines)), "dupes": dupes,
                  "chars": sum(len(l) for l in lines)}))
raise SystemExit(0 if len(lines) >= 20 else 1)
'''


# ------------------------------------------------------------ model planner
PLAN_SCHEMA_HINT = """Return ONLY JSON:
{"goal": str, "steps": [{"id": "s1", "title": str, "tool": str, "args": {}, "depends_on": [], "why": str}]}
Rules: use only the tools listed; ids unique; depends_on must reference earlier ids;
maximum 8 steps; do not invent tool names."""


def model_plan(intent: Intent, providers_available: list[str], complete_fn) -> Plan | None:
    """Ask a capable model for a plan. Returns None on any defect (caller falls back)."""
    catalogue = registry.catalogue_prompt()
    prompt = [
        {"role": "system", "content":
            "You are KAIRO 7.1's planner. Produce a minimal, executable plan using only the "
            "given tools. Prefer verifying with real execution over describing. " + PLAN_SCHEMA_HINT},
        {"role": "user", "content":
            f"User request: {intent.goal}\nDetected intent: {intent.kind}\n"
            f"Project kind: {intent.project_kind or 'n/a'}\n\nAvailable tools:\n{catalogue}"},
    ]
    try:
        raw = complete_fn(prompt)
    except Exception:
        return None
    data = _extract_json(raw)
    if not data or not isinstance(data.get("steps"), list):
        return None
    steps: list[Step] = []
    seen: set[str] = set()
    for i, raw_step in enumerate(data["steps"][:8]):
        if not isinstance(raw_step, dict):
            return None
        tool = str(raw_step.get("tool", ""))
        if tool and tool not in providers_available:
            return None
        sid = str(raw_step.get("id") or f"s{i+1}")
        if sid in seen:
            return None
        seen.add(sid)
        deps = [d for d in raw_step.get("depends_on", []) if isinstance(d, str)]
        if any(d not in seen for d in deps):
            return None
        args = raw_step.get("args") or {}
        if not isinstance(args, dict):
            return None
        steps.append(Step(id=sid, title=str(raw_step.get("title", tool or sid))[:200],
                          tool=tool, args=args, depends_on=deps,
                          why=str(raw_step.get("why", ""))[:300]))
    if not steps:
        return None
    plan = Plan(goal=intent.goal, intent=intent, steps=steps, source="model")
    plan.notes.append("Plan produced by the attached model and schema-validated by KAIRO.")
    return plan


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fence.group(1) if fence else None
    if candidate is None:
        start = text.find("{")
        end = text.rfind("}")
        candidate = text[start:end + 1] if start >= 0 and end > start else None
    if not candidate:
        return None
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        try:
            return json.loads(re.sub(r",\s*([}\]])", r"\1", candidate))
        except json.JSONDecodeError:
            return None


def build_plan(intent: Intent, context: dict, complete_fn=None,
               tools_available: list[str] | None = None,
               allow_model_planning: bool = False) -> Plan:
    if allow_model_planning and complete_fn is not None:
        plan = model_plan(intent, tools_available or registry.names(), complete_fn)
        if plan:
            return plan
    plan = heuristic_plan(intent, context)
    if allow_model_planning:
        plan.notes.append("Model planning was rejected or unavailable; deterministic recipe used.")
    return plan
