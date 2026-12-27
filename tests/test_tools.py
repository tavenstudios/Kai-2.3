"""Tool-level tests: every tool must actually do what its description claims."""
from __future__ import annotations

import pytest

import kairo.runtime.tools  # noqa: F401  (registers all tools)
from kairo.runtime.tools.base import ToolContext, registry
from kairo.runtime.tools.project import read_meta


@pytest.fixture()
def ctx(workspace, executor):
    return ToolContext(user_id="tester", project_id="test-project", workspace=workspace,
                       executor=executor, approve=lambda action, detail: True)


def test_registry_exposes_the_full_toolset():
    names = registry.names()
    for required in ("fs_write", "fs_edit", "python_run", "shell_run", "test_run",
                     "project_scaffold", "preview_start", "preview_status", "web_fetch",
                     "doc_write", "git_init", "package_install"):
        assert required in names, f"{required} is not registered"
    assert len(names) >= 20
    for spec in registry.list():
        assert spec["description"], "every tool needs a description for the planner"
        assert isinstance(spec["params"], dict)


def test_unknown_tool_raises(ctx):
    with pytest.raises(Exception):
        registry.get("not_a_tool")


def test_fs_tools_roundtrip(ctx):
    w = registry.get("fs_write").invoke(ctx, {"path": "notes/a.txt", "content": "hello"})
    assert w.ok
    r = registry.get("fs_read").invoke(ctx, {"path": "notes/a.txt"})
    assert r.ok and r.output == "hello"
    e = registry.get("fs_edit").invoke(ctx, {"path": "notes/a.txt", "old": "hello", "new": "world"})
    assert e.ok
    s = registry.get("fs_search").invoke(ctx, {"pattern": "world"})
    assert s.ok and s.data["count"] == 1
    t = registry.get("fs_tree").invoke(ctx, {})
    assert t.ok and any("notes/a.txt" == entry["path"] for entry in t.data["entries"])


def test_fs_read_missing_file_fails_cleanly(ctx):
    res = registry.get("fs_read").invoke(ctx, {"path": "nope.txt"})
    assert res.ok is False and "does not exist" in res.error


def test_fs_delete_requires_approval(ctx, workspace):
    workspace.write("gone.txt", "x")
    ctx.approve = lambda action, detail: False
    res = registry.get("fs_delete").invoke(ctx, {"path": "gone.txt"})
    assert res.ok is False and "approval" in res.error.lower()
    assert workspace.exists("gone.txt")
    ctx.approve = lambda action, detail: True
    assert registry.get("fs_delete").invoke(ctx, {"path": "gone.txt"}).ok
    assert not workspace.exists("gone.txt")


def test_python_run_executes_in_workspace(ctx, workspace):
    res = registry.get("python_run").invoke(ctx, {"code": "print(2 + 2)"})
    assert res.ok and "4" in res.output
    assert workspace.disk_usage() >= 0


def test_shell_run_reports_nonzero_exit(ctx):
    res = registry.get("shell_run").invoke(ctx, {"command": "exit 3"})
    assert res.ok is False and res.data["exit_code"] == 3


def test_project_scaffold_creates_a_runnable_project(ctx, workspace, executor):
    res = registry.get("project_scaffold").invoke(
        ctx, {"kind": "python_cli", "title": "Word Analyser", "brief": "counts words"})
    assert res.ok, res.error
    meta = read_meta(workspace)
    assert meta["kind"] == "python_cli"
    assert workspace.exists("main.py") and workspace.exists("selftest.py")
    run = executor.run_python(file="main.py", args=["--demo"])
    assert run.ok, run.text()
    assert "words" in run.stdout


@pytest.mark.parametrize("kind", ["static_web", "html5_game", "data_report", "fastapi_service"])
def test_every_scaffold_kind_is_valid(ctx, workspace, executor, kind):
    res = registry.get("project_scaffold").invoke(
        ctx, {"kind": kind, "title": "Demo", "brief": "test project"})
    assert res.ok, res.error
    meta = read_meta(workspace)
    assert meta["run_command"], "a scaffold must declare how to run it"
    files = {e["path"] for e in workspace.tree() if e["type"] == "file"}
    assert files, "scaffold produced no files"
    for name in files:
        assert workspace.read(name) is not None


def test_scaffold_test_command_passes(ctx, executor, workspace):
    registry.get("project_scaffold").invoke(
        ctx, {"kind": "data_report", "title": "Metrics", "brief": "monthly"})
    res = registry.get("test_run").invoke(ctx, {})
    assert res.ok, res.output
    assert workspace.exists("report.html")


def test_project_inspect_reports_stack(ctx, workspace):
    registry.get("project_scaffold").invoke(
        ctx, {"kind": "fastapi_service", "title": "Svc", "brief": "api"})
    res = registry.get("project_inspect").invoke(ctx, {})
    assert res.ok
    assert res.data["meta"]["kind"] == "fastapi_service"
    assert "python fastapi" in res.data["meta"]["stack"]


def test_doc_write_produces_files(ctx, workspace):
    md = registry.get("doc_write").invoke(
        ctx, {"path": "report.md", "title": "Findings", "body": "- one\n- two"})
    assert md.ok and "Findings" in workspace.read("report.md")
    html = registry.get("doc_write").invoke(
        ctx, {"path": "report.html", "title": "Findings", "body": "## Section\ntext",
              "format": "html"})
    assert html.ok and "<h2>Section</h2>" in workspace.read("report.html")


def test_web_fetch_blocks_private_addresses(ctx):
    for url in ("http://127.0.0.1:8000/", "http://localhost/", "http://169.254.169.254/"):
        res = registry.get("web_fetch").invoke(ctx, {"url": url})
        assert res.ok is False
        assert "private" in res.error.lower() or "loopback" in res.error.lower()


def test_web_fetch_rejects_non_http_schemes(ctx):
    res = registry.get("web_fetch").invoke(ctx, {"url": "file:///etc/passwd"})
    assert res.ok is False and "http" in res.error.lower()


def test_git_init_and_commit(ctx, workspace):
    registry.get("project_scaffold").invoke(
        ctx, {"kind": "python_cli", "title": "Git Test", "brief": "x"})
    init = registry.get("git_init").invoke(ctx, {})
    assert init.ok, init.output
    assert workspace.exists(".git")
    workspace.write("extra.txt", "change")
    commit = registry.get("git_commit").invoke(ctx, {"message": "add extra file"})
    assert commit.ok, commit.output
    status = registry.get("git_status").invoke(ctx, {})
    assert "add extra file" in status.output


def test_preview_lifecycle(ctx, tmp_path):
    from kairo.runtime.preview import previews
    registry.get("project_scaffold").invoke(
        ctx, {"kind": "static_web", "title": "Preview Test", "brief": "x"})
    started = registry.get("preview_start").invoke(ctx, {"timeout": 25})
    try:
        assert started.ok, started.error
        assert started.data["status"] == "running"
        status = registry.get("preview_status").invoke(ctx, {})
        assert status.ok and status.data["status"] == "running"
        logs = registry.get("preview_logs").invoke(ctx, {})
        assert logs.ok
    finally:
        registry.get("preview_stop").invoke(ctx, {})
    assert previews.status("test-project") is None


def test_export_produces_a_zip(ctx):
    registry.get("project_scaffold").invoke(
        ctx, {"kind": "python_cli", "title": "Zip", "brief": "x"})
    res = registry.get("project_export").invoke(ctx, {})
    assert res.ok and res.data["files"] >= 2
    from kairo.config import settings
    assert (settings.paths.exports / res.data["archive"]).exists()
