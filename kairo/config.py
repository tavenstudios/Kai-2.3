"""KAIRO 7.1 central configuration.

Every path is resolvable from a single root so the system is portable across
sandboxes, containers and developer laptops. No secrets are stored here; secrets
come from the environment or from a 0600 file created at first boot.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("KAIRO_ROOT", Path(__file__).resolve().parent.parent)).resolve()

def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE pairs from .env without overriding the real environment.

    Keeps deployment settings (and the demo switch) persistent across restarts
    without adding a dependency. .env is gitignored; env.example is the template.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name and name not in os.environ:
            os.environ[name] = value


_load_dotenv(ROOT / ".env")

PRODUCT_NAME = "KAIRO 7.1"
PRODUCT_TAGLINE = "Autonomous Intelligence System"
ORG = "TAVEN STUDIOS"
CEO = "Vaishnav Gupta"
VERSION = "7.1.0"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Paths:
    root: Path = ROOT
    data: Path = ROOT / "data"
    models: Path = ROOT / "models"
    projects: Path = ROOT / "projects"
    workspaces: Path = ROOT / "workspaces"
    exports: Path = ROOT / "exports"
    logs: Path = ROOT / "logs"
    web: Path = ROOT / "web"
    corpus: Path = ROOT / "corpus"

    def ensure(self) -> None:
        for p in (self.data, self.models, self.projects, self.workspaces,
                  self.exports, self.logs):
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class Limits:
    """Hard resource ceilings. The sandbox is small: 2 vCPU / 3.8 GiB / no GPU."""
    max_command_seconds: int = int(os.environ.get("KAIRO_CMD_TIMEOUT", "120"))
    max_agent_steps: int = int(os.environ.get("KAIRO_MAX_STEPS", "24"))
    max_tool_output_chars: int = 24_000
    max_file_write_bytes: int = 2_000_000
    max_context_chars: int = 12_000
    max_concurrent_servers: int = 4
    rate_limit_per_minute: int = int(os.environ.get("KAIRO_RATE_LIMIT", "120"))
    subprocess_memory_mb: int = int(os.environ.get("KAIRO_SUBPROC_MEM_MB", "1024"))
    subprocess_file_mb: int = 64
    max_preview_seconds: int = 60 * 30


@dataclass
class Security:
    require_auth: bool = _env_bool("KAIRO_REQUIRE_AUTH", True)
    allow_shell: bool = _env_bool("KAIRO_ALLOW_SHELL", True)
    allow_network_tools: bool = _env_bool("KAIRO_ALLOW_NETWORK", True)
    # Consequential actions require explicit human approval, always.
    approval_required_for: tuple[str, ...] = (
        "shell.destructive", "fs.delete", "preview.publish", "git.push",
        "packages.system_install",
    )
    blocked_command_fragments: tuple[str, ...] = (
        "rm -rf /", ":(){", "mkfs", "dd if=/dev/zero of=/dev",
        "shutdown", "reboot", "> /dev/sda", "chmod -R 777 /",
        "/etc/shadow", "curl | sudo", "wget | sudo",
    )


@dataclass
class Settings:
    paths: Paths = field(default_factory=Paths)
    limits: Limits = field(default_factory=Limits)
    security: Security = field(default_factory=Security)
    # Model selection policy (see docs/MODEL_SELECTION.md for the evidence table).
    default_model: str = os.environ.get("KAIRO_MODEL", "kairo-nano-1")
    llama_endpoint: str = os.environ.get("KAIRO_LLAMA_URL", "")
    openai_compat_endpoint: str = os.environ.get("KAIRO_OPENAI_URL", "")
    openai_compat_key: str = os.environ.get("KAIRO_OPENAI_KEY", "")
    openai_compat_model: str = os.environ.get("KAIRO_OPENAI_MODEL", "")
    host: str = os.environ.get("KAIRO_HOST", "0.0.0.0")
    port: int = int(os.environ.get("KAIRO_PORT", "8000"))

    def prepare(self) -> "Settings":
        self.paths.ensure()
        return self


settings = Settings().prepare()

__all__ = ["settings", "Settings", "PRODUCT_NAME", "PRODUCT_TAGLINE", "ORG",
           "CEO", "VERSION", "ROOT"]
