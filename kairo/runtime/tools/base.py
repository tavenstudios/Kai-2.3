"""Tool abstraction: one contract for every capability KAIRO has.

Each tool declares a description, a JSON-schema style parameter map, a category, a
danger level and its own limits. The same registry feeds
  * the model (as a compact tool catalogue in the prompt),
  * the planner (capability→tool selection),
  * the executor (validation, permission checks, timeouts),
  * the UI (live tool activity),
  * the test suite (every tool has at least one real test).
"""
from __future__ import annotations

import time
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from ...util import clamp_text, get_logger, new_id

log = get_logger("kairo.tools")

SAFE = "safe"
CONSEQUENTIAL = "consequential"


class ToolError(RuntimeError):
    pass


class ApprovalDenied(ToolError):
    pass


@dataclass
class ToolResult:
    ok: bool
    output: str
    data: dict = field(default_factory=dict)
    error: str = ""
    artifacts: list[dict] = field(default_factory=list)
    duration: float = 0.0

    def as_dict(self) -> dict:
        return {"ok": self.ok, "output": clamp_text(self.output), "data": self.data,
                "error": self.error, "artifacts": self.artifacts,
                "duration": round(self.duration, 3)}

    @classmethod
    def fail(cls, message: str, **data) -> "ToolResult":
        return cls(False, f"error: {message}", data=data, error=message)


@dataclass
class ToolContext:
    user_id: str
    project_id: str
    workspace: Any                  # Workspace
    executor: Any                   # Executor
    emit: Callable[[dict], None] = lambda ev: None
    approve: Callable[[str, str], bool] = lambda action, detail: False
    cancel: threading.Event = field(default_factory=threading.Event)
    model_tier: str = "demo"

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise ToolError("cancelled by user")


class Tool:
    name: str = ""
    description: str = ""
    category: str = "general"
    danger: str = SAFE
    params: dict[str, str] = {}
    required: tuple[str, ...] = ()
    max_seconds: int = 120

    def run(self, ctx: ToolContext, **kwargs) -> ToolResult:  # pragma: no cover - abstract
        raise NotImplementedError

    # ---- validation shared by all tools
    def validate(self, kwargs: dict) -> None:
        missing = [r for r in self.required if kwargs.get(r) in (None, "")]
        if missing:
            raise ToolError(f"{self.name}: missing required parameter(s): {', '.join(missing)}")
        unknown = [k for k in kwargs if k not in self.params]
        if unknown:
            raise ToolError(f"{self.name}: unknown parameter(s): {', '.join(unknown)}")

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description,
                "category": self.category, "danger": self.danger,
                "params": self.params, "required": list(self.required),
                "max_seconds": self.max_seconds}

    def invoke(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.validate(args)
        started = time.time()
        try:
            result = self.run(ctx, **args)
        except ApprovalDenied as e:
            result = ToolResult.fail(f"approval denied: {e}")
        except (ToolError, ValueError, FileNotFoundError, PermissionError) as e:
            result = ToolResult.fail(f"{e.__class__.__name__}: {e}")
        except Exception as e:  # never let a tool crash the runtime
            log.exception("tool %s crashed", self.name)
            result = ToolResult.fail(f"internal error in {self.name}: {e.__class__.__name__}: {e}")
        result.duration = time.time() - started
        return result


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if not tool.name:
            raise ValueError("tool needs a name")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolError(f"unknown tool {name!r}")
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def list(self) -> list[dict]:
        return [self._tools[n].spec() for n in self.names()]

    def by_category(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for n in self.names():
            out.setdefault(self._tools[n].category, []).append(n)
        return out

    def catalogue_prompt(self) -> str:
        lines = []
        for n in self.names():
            t = self._tools[n]
            params = ", ".join(f"{k}:{v}" for k, v in t.params.items()) or "none"
            lines.append(f"- {t.name}({params}) — {t.description} [{t.category}]")
        return "\n".join(lines)


registry = ToolRegistry()


def register(tool: Tool) -> Tool:
    return registry.register(tool)
