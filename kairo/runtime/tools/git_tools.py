"""Git tools — version control inside the project workspace (never the KAIRO repo)."""
from __future__ import annotations

from .base import CONSEQUENTIAL, Tool, ToolContext, ToolResult, register
from ...util import clamp_text


class GitStatus(Tool):
    name = "git_status"
    description = "Show git status and the last few commits for the project workspace."
    category = "git"
    params = {}
    max_seconds = 30

    def run(self, ctx: ToolContext) -> ToolResult:
        if not ctx.workspace.exists(".git"):
            return ToolResult(True, "this project is not a git repository yet (use git_init)",
                              data={"is_repo": False})
        st = ctx.executor.run("git status --short --branch", timeout=20)
        lg = ctx.executor.run("git log --oneline -5 2>/dev/null || true", timeout=20)
        return ToolResult(True, clamp_text(f"{st.stdout}\n{lg.stdout}", 4000),
                          data={"is_repo": True, "clean": not st.stdout.strip()})


class GitInit(Tool):
    name = "git_init"
    description = "Initialise a git repository in the project workspace with a .gitignore."
    category = "git"
    params = {}
    max_seconds = 30

    def run(self, ctx: ToolContext) -> ToolResult:
        if not ctx.workspace.exists(".gitignore"):
            ctx.workspace.write(".gitignore",
                                ".venv/\n__pycache__/\n*.pyc\nnode_modules/\n.pytest_cache/\n", backup=False)
        res = ctx.executor.run("git init -q && git add -A && git -c user.email=kairo@taven "
                               "-c user.name=KAIRO commit -qm 'Initial commit by KAIRO 7.1'",
                               timeout=40)
        return ToolResult(res.ok, res.text(), data=res.as_dict())


class GitCommit(Tool):
    name = "git_commit"
    description = "Stage all changes and commit them with a message (workspace repo only)."
    category = "git"
    params = {"message": "str"}
    required = ("message",)
    max_seconds = 60

    def run(self, ctx: ToolContext, message: str) -> ToolResult:
        if not ctx.workspace.exists(".git"):
            raise ValueError("project is not a git repository; run git_init first")
        safe = message.replace('"', "'")[:300]
        res = ctx.executor.run(
            f'git add -A && git -c user.email=kairo@taven -c user.name=KAIRO commit -qm "{safe}"',
            timeout=45)
        if not res.ok and "nothing to commit" in (res.stdout + res.stderr):
            return ToolResult(True, "nothing to commit — workspace already up to date")
        return ToolResult(res.ok, res.text(), data=res.as_dict())


class GitDiff(Tool):
    name = "git_diff"
    description = "Show the current uncommitted diff (useful for self-review before committing)."
    category = "git"
    params = {"stat_only": "bool (optional)"}
    max_seconds = 30

    def run(self, ctx: ToolContext, stat_only: bool = False) -> ToolResult:
        if not ctx.workspace.exists(".git"):
            return ToolResult.fail("not a git repository")
        res = ctx.executor.run(f"git diff {'--stat' if stat_only else ''}", timeout=20)
        return ToolResult(res.ok, res.text(), data=res.as_dict())


for t in (GitStatus(), GitInit(), GitCommit(), GitDiff()):
    register(t)
