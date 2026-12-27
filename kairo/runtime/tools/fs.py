"""Filesystem tools. All paths are jailed to the project workspace."""
from __future__ import annotations

from .base import CONSEQUENTIAL, SAFE, Tool, ToolContext, ToolResult, register
from ...util import clamp_text


class FsTree(Tool):
    name = "fs_tree"
    description = "List the project directory tree (files, dirs, sizes)."
    category = "filesystem"
    params = {"depth": "int (optional, default 4)"}
    max_seconds = 20

    def run(self, ctx: ToolContext, depth: int = 4) -> ToolResult:
        ctx.check_cancel()
        entries = ctx.workspace.tree(max_depth=int(depth))
        if not entries:
            return ToolResult(True, "workspace is empty", data={"entries": []})
        lines = [f"{'d' if e['type'] == 'dir' else 'f'} {e['path']}"
                 f"{' (' + str(e['size']) + 'B)' if e.get('size') else ''}" for e in entries]
        return ToolResult(True, clamp_text("\n".join(lines), 6000),
                          data={"entries": entries, "count": len(entries)})


class FsRead(Tool):
    name = "fs_read"
    description = "Read a text file from the project."
    category = "filesystem"
    params = {"path": "str", "max_bytes": "int (optional)"}
    required = ("path",)
    max_seconds = 20

    def run(self, ctx: ToolContext, path: str, max_bytes: int | None = None) -> ToolResult:
        ctx.check_cancel()
        content = ctx.workspace.read(path, int(max_bytes) if max_bytes else None)
        return ToolResult(True, content, data={"path": path, "chars": len(content)})


class FsWrite(Tool):
    name = "fs_write"
    description = "Create or overwrite a file with the given content. Backs up previous content."
    category = "filesystem"
    params = {"path": "str", "content": "str"}
    required = ("path", "content")
    max_seconds = 30

    def run(self, ctx: ToolContext, path: str, content: str) -> ToolResult:
        ctx.check_cancel()
        info = ctx.workspace.write(path, content)
        verb = "created" if info["created"] else "updated"
        return ToolResult(True, f"{verb} {path} ({info['bytes']} bytes)",
                          data=info, artifacts=[{"path": path, "kind": "file"}])


class FsEdit(Tool):
    name = "fs_edit"
    description = "Replace exactly one occurrence of `old` with `new` in a file (surgical edit)."
    category = "filesystem"
    params = {"path": "str", "old": "str", "new": "str"}
    required = ("path", "old", "new")
    max_seconds = 30

    def run(self, ctx: ToolContext, path: str, old: str, new: str) -> ToolResult:
        ctx.check_cancel()
        info = ctx.workspace.edit(path, old, new)
        return ToolResult(True, f"edited {path} ({info['replaced_chars']}→{info['with_chars']} chars)",
                          data=info, artifacts=[{"path": path, "kind": "file"}])


class FsMkdir(Tool):
    name = "fs_mkdir"
    description = "Create a directory inside the project."
    category = "filesystem"
    params = {"path": "str"}
    required = ("path",)
    max_seconds = 10

    def run(self, ctx: ToolContext, path: str) -> ToolResult:
        return ToolResult(True, f"created directory {path}", data=ctx.workspace.mkdir(path))


class FsDelete(Tool):
    name = "fs_delete"
    description = "Delete a file or directory. Requires human approval."
    category = "filesystem"
    danger = CONSEQUENTIAL
    params = {"path": "str"}
    required = ("path",)
    max_seconds = 30

    def run(self, ctx: ToolContext, path: str) -> ToolResult:
        if not ctx.approve("fs.delete", f"delete {path} in project {ctx.project_id}"):
            from .base import ApprovalDenied
            raise ApprovalDenied(f"fs_delete {path}")
        return ToolResult(True, f"deleted {path}", data=ctx.workspace.delete(path))


class FsSearch(Tool):
    name = "fs_search"
    description = "Regex search across project files; returns file, line number and text."
    category = "filesystem"
    params = {"pattern": "str (regex)", "glob": "str (optional, default *)"}
    required = ("pattern",)
    max_seconds = 30

    def run(self, ctx: ToolContext, pattern: str, glob: str = "*") -> ToolResult:
        ctx.check_cancel()
        hits = ctx.workspace.search(pattern, glob)
        if not hits:
            return ToolResult(True, f"no matches for {pattern!r}", data={"hits": []})
        body = "\n".join(f"{h['file']}:{h['line']}: {h['text']}" for h in hits)
        return ToolResult(True, clamp_text(body, 8000),
                          data={"hits": hits, "count": len(hits)})


for t in (FsTree(), FsRead(), FsWrite(), FsEdit(), FsMkdir(), FsDelete(), FsSearch()):
    register(t)
