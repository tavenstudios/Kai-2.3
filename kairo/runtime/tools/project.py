"""Project building tools: scaffold real runnable projects, inspect, export."""
from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

from .base import SAFE, Tool, ToolContext, ToolResult, register
from .. import templates
from ...util import clamp_text

META_FILE = "kairo.project.json"


def read_meta(workspace) -> dict:
    p = workspace.root / META_FILE
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return {}


class ProjectScaffold(Tool):
    name = "project_scaffold"
    description = (
        "Create a complete working starter project in the workspace: website, FastAPI service, "
        "Python CLI, HTML5 game or data report. Writes real files and a run command.")
    category = "project"
    params = {"kind": "str (static_web|fastapi_service|python_cli|html5_game|data_report)",
              "title": "str", "brief": "str (what the project should do)"}
    required = ("kind", "title")
    max_seconds = 60

    def run(self, ctx: ToolContext, kind: str, title: str, brief: str = "") -> ToolResult:
        ctx.check_cancel()
        resolved, scaffold = templates.build(kind, title, brief or title)
        written = []
        for rel, content in scaffold.files.items():
            ctx.workspace.write(rel, content, backup=False)
            written.append(rel)
        meta = read_meta(ctx.workspace)
        meta.update({
            "title": title, "brief": brief, "kind": resolved, "stack": scaffold.stack,
            "run_command": scaffold.run_command, "preview": scaffold.preview,
            "entry": scaffold.entry, "notes": scaffold.notes, "tests": scaffold.tests,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        ctx.workspace.write(META_FILE, json.dumps(meta, indent=2), backup=False)
        ctx.emit({"type": "project", "kind": resolved, "files": written,
                  "run_command": scaffold.run_command})
        summary = "\n".join([
            f"scaffolded '{title}' as {resolved} ({scaffold.stack})",
            f"files: {', '.join(written)}",
            f"run: {scaffold.run_command or '(run manually)'}",
            f"preview: {'yes' if scaffold.preview else 'no'}",
        ])
        return ToolResult(True, summary,
                          data={"kind": resolved, "files": written, "meta": meta},
                          artifacts=[{"path": f, "kind": "file"} for f in written])


class ProjectInspect(Tool):
    name = "project_inspect"
    description = ("Summarise the project: stack, entry points, run command, file counts, "
                   "detected dependencies and any TODOs. Use this before changing unfamiliar code.")
    category = "project"
    params = {}
    max_seconds = 30

    def run(self, ctx: ToolContext) -> ToolResult:
        ctx.check_cancel()
        ws = ctx.workspace
        meta = read_meta(ws)
        entries = ws.tree(max_depth=4, max_entries=300)
        files = [e for e in entries if e["type"] == "file"]
        by_ext: dict[str, int] = {}
        for f in files:
            ext = Path(f["path"]).suffix or "(none)"
            by_ext[ext] = by_ext.get(ext, 0) + 1
        deps = []
        for name in ("requirements.txt", "package.json", "pyproject.toml"):
            if ws.exists(name):
                deps.append(name)
        todos = ws.search(r"TODO|FIXME|XXX", "*.py")[:10]
        lines = [
            f"title: {meta.get('title', '(unnamed)')}",
            f"kind: {meta.get('kind', 'unknown')}  stack: {meta.get('stack', 'unknown')}",
            f"run command: {meta.get('run_command') or '(not set)'}",
            f"previewable: {meta.get('preview', False)}",
            f"files: {len(files)}  bytes: {ws.disk_usage()}",
            f"by extension: {dict(sorted(by_ext.items(), key=lambda kv: -kv[1])[:8])}",
            f"dependency manifests: {deps or 'none'}",
        ]
        if todos:
            lines.append("outstanding markers: " + "; ".join(
                f"{t['file']}:{t['line']} {t['text'][:60]}" for t in todos[:5]))
        return ToolResult(True, "\n".join(lines),
                          data={"meta": meta, "files": files, "todos": todos})


class ProjectExport(Tool):
    name = "project_export"
    description = "Package the project into a ZIP archive under exports/ and return its path."
    category = "project"
    params = {"filename": "str (optional)"}
    max_seconds = 120

    def run(self, ctx: ToolContext, filename: str = "") -> ToolResult:
        ctx.check_cancel()
        from ...config import settings
        settings.paths.exports.mkdir(parents=True, exist_ok=True)
        safe_name = (filename or f"{ctx.project_id}-{int(time.time())}.zip").replace("/", "_")
        if not safe_name.endswith(".zip"):
            safe_name += ".zip"
        out = settings.paths.exports / safe_name
        skip = {".venv", "node_modules", "__pycache__", ".git", ".pytest_cache"}
        count = 0
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for p in ctx.workspace.root.rglob("*"):
                if any(part in skip for part in p.parts):
                    continue
                if p.is_file() and not p.name.endswith(".pyc"):
                    z.write(p, p.relative_to(ctx.workspace.root))
                    count += 1
        size = out.stat().st_size
        return ToolResult(True, f"exported {count} files to {out.name} ({size} bytes)",
                          data={"archive": out.name, "files": count, "bytes": size,
                                "download": f"/api/projects/{ctx.project_id}/export/{out.name}"},
                          artifacts=[{"path": out.name, "kind": "archive"}])


for t in (ProjectScaffold(), ProjectInspect(), ProjectExport()):
    register(t)
