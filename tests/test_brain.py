"""Brain tests: intent, planning, execution, verification, approvals, cancellation."""
from __future__ import annotations

import threading

import pytest

import kairo.runtime.tools  # noqa: F401
from kairo.brain.executor import Executor, Session
from kairo.brain.intent import detect
from kairo.brain.planner import Plan, Step, heuristic_plan, model_plan, _extract_json
from kairo.brain.verifier import verify


# ------------------------------------------------------------------- intents
@pytest.mark.parametrize("text,expected", [
    ("Build me a portfolio website", "build_project"),
    ("Make a playable browser game", "build_project"),
    ("Create a Python CLI tool that analyses text", "build_project"),
    ("Fix the failing test in main.py", "modify_code"),
    ("Research the latest Python release", "research"),
    ("Analyse this CSV for trends", "analyze_data"),
    ("Please remember that I prefer dark interfaces", "memory"),
    ("What is a transformer?", "explain"),
])
def test_intent_classification(text, expected):
    assert detect(text).kind == expected


@pytest.mark.parametrize("text,kind", [
    ("Build me a website", "static_web"),
    ("Make a game with canvas", "html5_game"),
    ("Create a REST API backend", "fastapi_service"),
    ("Build a dashboard report", "data_report"),
    ("Write a python script for automation", "python_cli"),
])
def test_project_kind_detection(text, kind):
    assert detect(text).project_kind == kind


def test_title_extraction():
    assert detect("Build me a portfolio website").title == "Portfolio Website"
    assert detect("Make a playable browser game and start the preview").title == \
        "Playable Browser Game"


def test_vague_request_asks_for_clarification():
    intent = detect("build")
    assert intent.needs_clarification is True
    assert intent.clarification_question


def test_constraints_extracted():
    intent = detect("Build a responsive mobile website with tests")
    assert "responsive" in intent.constraints
    assert "tests_required" in intent.constraints


# ------------------------------------------------------------------- planning
def _assert_plan_integrity(plan: Plan):
    from kairo.runtime.tools.base import registry
    seen: set[str] = set()
    for step in plan.steps:
        if step.tool:
            assert step.tool in registry.names(), f"unregistered tool {step.tool}"
        for dep in step.depends_on:
            assert dep in seen, f"dependency {dep} not declared before {step.id}"
        seen.add(step.id)


@pytest.mark.parametrize("text", [
    "Build me a website", "Make a game", "Create an API service",
    "Build a data report", "Build a python CLI", "Fix a bug in app.py",
    "Research the latest Django release", "Analyse this dataset",
])
def test_heuristic_plans_are_valid(text):
    plan = heuristic_plan(detect(text))
    assert plan.steps
    assert plan.source == "heuristic"
    _assert_plan_integrity(plan)


def test_build_plan_includes_verification_step():
    plan = heuristic_plan(detect("Build me a website"))
    assert any(s.tool in ("preview_status", "project_inspect") for s in plan.steps)


def test_model_plan_is_rejected_when_invalid():
    def bad_complete(_messages):
        return '{"steps": [{"id": "s1", "tool": "launch_missiles", "args": {}}]}'

    plan = model_plan(detect("Build a website"), ["fs_write"], bad_complete)
    assert plan is None, "a plan naming an unknown tool must be rejected"


def test_model_plan_accepted_when_valid():
    def good_complete(_messages):
        return ('```json\n{"goal": "build", "steps": ['
                '{"id": "s1", "title": "write", "tool": "fs_write", '
                '"args": {"path": "a.txt", "content": "x"}, "depends_on": []}]}\n```')

    plan = model_plan(detect("Build a website"), ["fs_write"], good_complete)
    assert plan is not None and plan.source == "model"
    assert plan.steps[0].tool == "fs_write"


def test_extract_json_handles_fences_and_trailing_commas():
    assert _extract_json('text ```json\n{"a": 1}\n``` more') == {"a": 1}
    assert _extract_json('{"a": 1,}') == {"a": 1}
    assert _extract_json("not json") is None


# ------------------------------------------------------------------ execution
def _session(workspace, executor, store, emit=None, approve=lambda a, d: True, cancel=None):
    s = Session(user_id="tester", project_id="test-project", workspace=workspace,
                executor=executor, store=store, model_tier="demo")
    if emit:
        s.emit = emit
    s.approve = approve
    if cancel is not None:
        s.cancel = cancel
    return s


def test_executor_runs_real_tools_and_verifies(workspace, executor, store):
    events: list[dict] = []
    session = _session(workspace, executor, store, emit=events.append)
    from kairo.brain.intent import Intent
    intent = Intent("build_project", 1.0, "Build me a python CLI tool", "python_cli", title="Cli")
    plan = heuristic_plan(intent)
    outcome = Executor(session).run(plan)
    assert outcome["verification"]["state"] == "completed", outcome["summary"]
    assert workspace.exists("main.py")
    assert any(e["type"] == "step_done" for e in events)
    assert any(e["type"] == "plan_complete" for e in events)


def test_executor_reports_failure_honestly(workspace, executor, store):
    session = _session(workspace, executor, store)
    from kairo.brain.intent import Intent
    intent = Intent("run_command", 1.0, "run a command that fails")
    plan = Plan(goal="run a bad command", intent=intent,
                steps=[Step("s1", "fail deliberately", "shell_run",
                            {"command": "exit 7"}, repair=False)])
    outcome = Executor(session).run(plan)
    assert outcome["verification"]["state"] == "incomplete"
    assert "NOT reporting success" in outcome["verification"]["summary"]
    assert plan.steps[0].status == "failed"


def test_executor_honours_dependency_order(workspace, executor, store):
    order: list[str] = []
    session = _session(workspace, executor, store)
    session.emit = lambda ev: order.append(ev.get("id", "")) if ev["type"] == "step_done" else None
    plan = Plan(goal="order", intent=detect("build"),
                steps=[Step("a", "write", "fs_write", {"path": "x.txt", "content": "1"}),
                       Step("b", "read", "fs_read", {"path": "x.txt"}, depends_on=["a"])])
    Executor(session).run(plan)
    assert order.index("a") < order.index("b")


def test_cancellation_stops_a_plan(workspace, executor, store):
    cancel = threading.Event()
    session = _session(workspace, executor, store, cancel=cancel)
    cancel.set()
    plan = Plan(goal="cancel", intent=detect("build"), steps=[
        Step("a", "write", "fs_write", {"path": "y.txt", "content": "1"}),
        Step("b", "read", "fs_read", {"path": "y.txt"}, depends_on=["a"])])
    Executor(session).run(plan)
    assert plan.steps[0].status == "skipped"
    assert "cancelled" in " ".join(plan.notes)


def test_denied_approval_prevents_the_action(workspace, executor, store):
    workspace.write("keep.txt", "important")
    session = _session(workspace, executor, store, approve=lambda a, d: False)
    plan = Plan(goal="delete", intent=detect("delete"),
                steps=[Step("s1", "delete file", "fs_delete", {"path": "keep.txt"})])
    Executor(session).run(plan)
    assert workspace.exists("keep.txt")
    assert plan.steps[0].status == "failed"


def test_verifier_detects_missing_artifacts(workspace, executor, store):
    session = _session(workspace, executor, store)
    plan = Plan(goal="nothing", intent=detect("build a website"), steps=[])
    result = verify(session, plan)
    assert result["ok"] is False
    assert result["state"] == "incomplete"
