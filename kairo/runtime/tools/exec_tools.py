"""Execution tools: Python, shell, dependency installation, tests.

Everything here actually runs. Tool results carry the real stdout/stderr and exit
code so the orchestrator can distinguish "I ran it" from "I described it".
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from .base import CONSEQUENTIAL, SAFE, ApprovalDenied, Tool, ToolContext, ToolResult, register
from ...config import settings
from ...util import clamp_text


class PythonRun(Tool):
    name = "python_run"
    description = ("Execute Python in the project sandbox and return real stdout/stderr/exit code. "
                   "Pass either `code` (snippet, run in a temp file) or `file` (existing script).")
    category = "execution"
    params = {"code": "str (optional)", "file": "str (optional)", "args": "str (optional, space separated)",
              "timeout": "int (optional seconds)"}
    max_seconds = 300

    def run(self, ctx: ToolContext, code: str | None = None, file: str | None = None,
            args: str = "", timeout: int | None = None) -> ToolResult:
        if not code and not file:
            raise ValueError("provide either `code` or `file`")
        ctx.check_cancel()
        t0 = ctx.model_tier
        res = ctx.executor.run_python(code=code, file=file,
                                      args=(args.split() if args else ()),
                                      timeout=timeout or settings.limits.max_command_seconds)
        ctx.emit({"type": "exec", "tool": self.name, "ok": res.ok,
                  "exit_code": res.exit_code, "duration": round(res.duration, 2),
                  "command": res.command[:200]})
        return ToolResult(res.ok, res.text(), data=res.as_dict())


class ShellRun(Tool):
    name = "shell_run"
    description = ("Run a shell command in the project workspace (jailed, time-limited, "
                   "resource-limited). Destructive commands need approval.")
    category = "execution"
    params = {"command": "str", "cwd": "str (optional, default .)", "timeout": "int (optional)"}
    required = ("command",)
    max_seconds = 300

    def run(self, ctx: ToolContext, command: str, cwd: str = ".", timeout: int | None = None) -> ToolResult:
        ctx.check_cancel()
        destructive = ctx.executor.is_destructive(command)
        if destructive and not ctx.approve("shell.destructive", f"run: {command[:300]}"):
            raise ApprovalDenied(f"destructive command: {command[:120]}")
        res = ctx.executor.run(command, cwd=cwd, timeout=timeout, allow_destructive=destructive)
        ctx.emit({"type": "exec", "tool": self.name, "ok": res.ok,
                  "exit_code": res.exit_code, "duration": round(res.duration, 2),
                  "command": command[:200]})
        return ToolResult(res.ok, res.text(), data=res.as_dict())


class PackageInstall(Tool):
    name = "package_install"
    description = ("Install Python packages into the project's isolated virtualenv. "
                   "Creates the venv on first use. Never installs into KAIRO itself.")
    category = "packages"
    params = {"packages": "str (space separated, e.g. 'numpy pandas')"}
    required = ("packages",)
    max_seconds = 600

    def run(self, ctx: ToolContext, packages: str) -> ToolResult:
        ctx.check_cancel()
        safe = [p for p in packages.split() if re.fullmatch(r"[A-Za-z0-9_.\-\[\]=<>~!]+", p)]
        if not safe:
            raise ValueError("no valid package names supplied")
        venv = ctx.workspace.root / ".venv"
        if not venv.exists():
            created = ctx.executor.ensure_venv()
            if not created.ok:
                return ToolResult(False, f"could not create virtualenv:\n{created.text()}",
                                  data=created.as_dict())
        pip = venv / "bin" / "pip"
        if not pip.exists():
            return ToolResult(False, "virtualenv exists but pip is missing")
        cmd = f'"{pip}" install --no-input --disable-pip-version-check ' + " ".join(safe)
        res = ctx.executor.run(cmd, timeout=580)
        ctx.emit({"type": "packages", "ok": res.ok, "packages": safe})
        (ctx.workspace.root / "requirements.txt").write_text(
            self._merge_requirements(ctx, safe))
        return ToolResult(res.ok, res.text(), data={**res.as_dict(), "packages": safe})

    @staticmethod
    def _merge_requirements(ctx: ToolContext, new: list[str]) -> str:
        p = ctx.workspace.root / "requirements.txt"
        existing: list[str] = []
        if p.exists():
            existing = [l.strip() for l in p.read_text().splitlines() if l.strip()]
        names = {re.split(r"[=<>!~\[]", e)[0].lower(): e for e in existing}
        for spec in new:
            names[re.split(r"[=<>!~\[]", spec)[0].lower()] = spec
        return "\n".join(names.values()) + "\n"


class TestRun(Tool):
    name = "test_run"
    description = ("Run the project's tests: uses pytest if installed/configured, else "
                   "executes a named test script.")
    category = "testing"
    params = {"command": "str (optional override)", "timeout": "int (optional)"}
    max_seconds = 600

    def run(self, ctx: ToolContext, command: str | None = None, timeout: int | None = None) -> ToolResult:
        ctx.check_cancel()
        if command:
            res = ctx.executor.run(command, timeout=timeout or 300)
        else:
            res = self._auto(ctx)
        ctx.emit({"type": "test", "ok": res.ok, "exit_code": res.exit_code})
        return ToolResult(res.ok, res.text(), data=res.as_dict())

    @staticmethod
    def _auto(ctx: ToolContext):
        root: Path = ctx.workspace.root
        py = ctx.executor._python_bin()
        # A project may declare its own verification command; prefer it, since it
        # encodes what "working" means for that specific stack.
        try:
            from .project import read_meta
            declared = (read_meta(ctx.workspace) or {}).get("tests", "")
        except Exception:
            declared = ""
        if declared:
            return ctx.executor.run(declared, timeout=300)
        if (root / "tests").exists() or list(root.glob("test_*.py")):
            return ctx.executor.run(f'"{py}" -m pytest -q --maxfail=3', timeout=300)
        if (root / "selftest.py").exists():
            return ctx.executor.run(f'"{py}" selftest.py', timeout=180)
        return ctx.executor.run('echo "no tests configured in this project" ', timeout=15)


for t in (PythonRun(), ShellRun(), PackageInstall(), TestRun()):
    register(t)
