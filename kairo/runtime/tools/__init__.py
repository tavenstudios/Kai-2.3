"""Tool package — importing this package registers every KAIRO tool.

Each module imports `register` from `.base` and adds its tools at import time, so a
single `import kairo.runtime.tools` is enough to populate the registry. Keep this
list explicit: an unregistered tool is a silently missing capability.
"""
from __future__ import annotations

from . import base  # noqa: F401  (registry lives here)
from . import fs  # noqa: F401
from . import exec_tools  # noqa: F401
from . import project  # noqa: F401
from . import preview_tools  # noqa: F401
from . import research  # noqa: F401
from . import git_tools  # noqa: F401
from .base import Tool, ToolContext, ToolError, ToolResult, registry  # noqa: F401
