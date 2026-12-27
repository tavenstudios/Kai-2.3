"""Live preview tools — start, stop, inspect and read logs of real dev servers."""
from __future__ import annotations

from .base import SAFE, Tool, ToolContext, ToolResult, register
from .project import read_meta
from ..preview import previews
from ...util import clamp_text


class PreviewStart(Tool):
    name = "preview_start"
    description = ("Launch the project's application on a managed port and expose it at "
                   "the preview URL. Reports 'running' only once the port is actually open.")
    category = "preview"
    params = {"command": "str (optional; defaults to the project's run command)",
              "timeout": "int (optional seconds, default 30)"}
    max_seconds = 120

    def run(self, ctx: ToolContext, command: str | None = None, timeout: int = 30) -> ToolResult:
        ctx.check_cancel()
        meta = read_meta(ctx.workspace)
        cmd = command or meta.get("run_command", "")
        # A CLI or data job is not a server. Say so instead of launching it and reporting
        # a confusing port timeout.
        if not command and meta and meta.get("preview") is False:
            return ToolResult.fail(
                f"'{meta.get('kind', 'this project')}' is not a web application, so it has no "
                f"preview. Run it instead (e.g. `{cmd}`) and read the output.")
        if not cmd:
            return ToolResult.fail(
                "no run command known. Call project_inspect or pass an explicit command.")
        res = previews.start(ctx.project_id, cmd, ctx.workspace.root, timeout=float(timeout))
        ctx.emit({"type": "preview", **res})
        if res.get("status") == "running":
            return ToolResult(True,
                              f"preview running at {res['url']} (port {res['port']}, pid ok)",
                              data=res, artifacts=[{"path": res["url"], "kind": "preview"}])
        return ToolResult(False,
                          f"preview failed to start: {res.get('error', 'unknown error')}",
                          data=res)


class PreviewStop(Tool):
    name = "preview_stop"
    description = "Stop the project's running preview server."
    category = "preview"
    params = {}
    max_seconds = 30

    def run(self, ctx: ToolContext) -> ToolResult:
        cur = previews.status(ctx.project_id)
        if not cur:
            return ToolResult(True, "no preview was running")
        return ToolResult(True, "preview stopped", data=previews.stop(cur["id"]))


class PreviewStatus(Tool):
    name = "preview_status"
    description = "Check whether the project's preview is running, its port and uptime."
    category = "preview"
    params = {}
    max_seconds = 20

    def run(self, ctx: ToolContext) -> ToolResult:
        st = previews.status(ctx.project_id)
        if not st:
            return ToolResult(True, "no preview running for this project", data={"status": "stopped"})
        ok = st["status"] == "running"
        return ToolResult(ok, f"{st['status']} on port {st['port']} ({st['uptime']}s uptime)",
                          data=st)


class PreviewLogs(Tool):
    name = "preview_logs"
    description = "Read the tail of the preview server's log (stdout+stderr) to debug failures."
    category = "preview"
    params = {"lines": "int (optional, default 120)"}
    max_seconds = 20

    def run(self, ctx: ToolContext, lines: int = 120) -> ToolResult:
        text = previews.logs(ctx.project_id, int(lines))
        if not text:
            return ToolResult(True, "no preview log output yet")
        return ToolResult(True, clamp_text(text, 8000), data={"lines": lines})


for t in (PreviewStart(), PreviewStop(), PreviewStatus(), PreviewLogs()):
    register(t)
