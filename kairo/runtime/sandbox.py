"""Isolated execution + workspace management.

Real isolation primitives available without Docker on this host:
  * filesystem jail (every path resolved inside the project workspace),
  * POSIX rlimits (address space, CPU seconds, file size, open files, processes),
  * wall-clock timeouts with process-group kill,
  * sanitised environment (no host secrets, no API keys leaked into child env),
  * approval gate for destructive or consequential commands.

This is process-level isolation, not a VM. KAIRO documents that distinction rather
than overstating it (docs/SECURITY.md); the same interface accepts a Docker/Podman
driver when one is available.
"""
from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from ..config import settings
from ..util import clamp_text, get_logger, new_id, safe_relpath

log = get_logger("kairo.runtime.sandbox")

MAIN_PY = sys.executable


class SandboxViolation(PermissionError):
    pass


@dataclass
class ExecResult:
    ok: bool
    exit_code: int
    stdout: str
    stderr: str
    duration: float
    timed_out: bool = False
    command: str = ""
    cwd: str = ""

    def text(self, limit: int | None = None) -> str:
        parts = []
        if self.stdout.strip():
            parts.append(f"stdout:\n{self.stdout.rstrip()}")
        if self.stderr.strip():
            parts.append(f"stderr:\n{self.stderr.rstrip()}")
        if not parts:
            parts.append("(no output)")
        if self.timed_out:
            parts.insert(0, f"[timed out after {self.duration:.1f}s]")
        elif not self.ok:
            parts.insert(0, f"[exit code {self.exit_code}]")
        return clamp_text("\n".join(parts), limit)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "exit_code": self.exit_code,
                "stdout": clamp_text(self.stdout), "stderr": clamp_text(self.stderr),
                "duration": round(self.duration, 2), "timed_out": self.timed_out,
                "command": self.command, "cwd": self.cwd}


def _limits(mem_mb: int, cpu_seconds: int, file_mb: int) -> None:
    """preexec_fn: apply rlimits in the forked child before exec."""
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 1024 * 1024, mem_mb * 1024 * 1024))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 2))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_mb * 1024 * 1024, file_mb * 1024 * 1024))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    except (ValueError, OSError):
        pass
    # NOTE: do not call os.setsid() here — subprocess is started with
    # start_new_session=True, so a second setsid() raises EPERM and kills the child.


class Workspace:
    """A single project's filesystem jail."""

    def __init__(self, project_id: str, root: Path | None = None):
        self.project_id = project_id
        base = root or settings.paths.projects
        self.root = safe_relpath(base, project_id)
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- inspection
    def path(self, rel: str) -> Path:
        return safe_relpath(self.root, rel)

    def exists(self, rel: str) -> bool:
        try:
            return self.path(rel).exists()
        except PermissionError:
            return False

    def tree(self, max_entries: int = 400, max_depth: int = 5) -> list[dict]:
        out: list[dict] = []
        skip = {".git", "node_modules", "__pycache__", ".venv", ".next", "dist", "build"}
        for dirpath, dirnames, filenames in os.walk(self.root):
            depth = len(Path(dirpath).relative_to(self.root).parts)
            dirnames[:] = sorted(d for d in dirnames if d not in skip)[:40]
            if depth >= max_depth:
                dirnames[:] = []
            for d in dirnames:
                p = Path(dirpath) / d
                out.append({"path": str(p.relative_to(self.root)), "type": "dir"})
            for f in sorted(filenames)[:60]:
                if f.endswith((".pyc",)) or f.startswith(".DS"):
                    continue
                p = Path(dirpath) / f
                try:
                    size = p.stat().st_size
                except OSError:
                    size = 0
                out.append({"path": str(p.relative_to(self.root)), "type": "file", "size": size})
            if len(out) > max_entries:
                break
        return out[:max_entries]

    def disk_usage(self) -> int:
        total = 0
        for dirpath, _, files in os.walk(self.root):
            for f in files:
                try:
                    total += (Path(dirpath) / f).stat().st_size
                except OSError:
                    pass
        return total

    # ------------------------------------------------------------- mutation
    def read(self, rel: str, max_bytes: int | None = None) -> str:
        p = self.path(rel)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"{rel} does not exist in this project")
        limit = max_bytes or settings.limits.max_file_write_bytes
        data = p.read_bytes()[:limit]
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return f"[binary file: {len(data)} bytes, preview unavailable]"

    def write(self, rel: str, content: str, backup: bool = True) -> dict:
        p = self.path(rel)
        size = len(content.encode("utf-8"))
        if size > settings.limits.max_file_write_bytes:
            raise ValueError(f"file too large ({size} bytes > "
                             f"{settings.limits.max_file_write_bytes})")
        p.parent.mkdir(parents=True, exist_ok=True)
        created = not p.exists()
        backup_path = None
        if backup and not created:
            bak = p.with_suffix(p.suffix + f".bak.{int(time.time())}")
            shutil.copy2(p, bak)
            backup_path = str(bak.relative_to(self.root))
        p.write_text(content, encoding="utf-8")
        return {"path": rel, "bytes": size, "created": created, "backup": backup_path}

    def edit(self, rel: str, old: str, new: str) -> dict:
        current = self.read(rel)
        count = current.count(old)
        if count == 0:
            raise ValueError("`old` text not found; nothing changed")
        if count > 1:
            raise ValueError(f"`old` text matches {count} times; make it unique")
        updated = current.replace(old, new, 1)
        res = self.write(rel, updated)
        return {**res, "replaced_chars": len(old), "with_chars": len(new)}

    def mkdir(self, rel: str) -> dict:
        p = self.path(rel)
        p.mkdir(parents=True, exist_ok=True)
        return {"path": rel, "type": "dir"}

    def delete(self, rel: str) -> dict:
        p = self.path(rel)
        if p == self.root:
            raise SandboxViolation("refusing to delete workspace root")
        if not p.exists():
            raise FileNotFoundError(rel)
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
        return {"path": rel, "deleted": True}

    def search(self, pattern: str, glob: str = "*") -> list[dict]:
        import re
        rx = re.compile(pattern)
        hits: list[dict] = []
        for p in self.root.rglob(glob):
            if not p.is_file() or any(s in p.parts for s in
                                      (".git", "node_modules", "__pycache__", ".venv")):
                continue
            try:
                for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if rx.search(line):
                        hits.append({"file": str(p.relative_to(self.root)), "line": i,
                                     "text": line.strip()[:200]})
                        if len(hits) >= 100:
                            return hits
            except OSError:
                continue
        return hits


def pinned_env(python_bin: str, extra: dict | None = None) -> dict:
    """Sanitised child env whose PATH resolves `python`/`pip`/`pytest` to KAIRO's
    pinned interpreter. Without this, a login shell resets PATH to /usr/bin and
    project commands run against the wrong interpreter."""
    env = sanitised_env(extra)
    py_dir = str(Path(python_bin).parent)
    env["PATH"] = py_dir + ":" + env.get("PATH", "")
    if (Path(py_dir).parent / "pyvenv.cfg").exists():
        env["VIRTUAL_ENV"] = str(Path(py_dir).parent)
    return env


def sanitised_env(extra: dict | None = None) -> dict:
    """Child processes never inherit KAIRO's secrets."""
    keep = {"PATH", "HOME", "LANG", "LC_ALL", "TZ", "PYTHONPATH", "VIRTUAL_ENV",
            "SYSTEMROOT", "TMPDIR", "TEMP"}
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env["HOME"] = os.environ.get("HOME", "/tmp")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    # Strip anything that looks like a credential even if it slipped through.
    for k in list(env):
        if any(t in k.upper() for t in ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")):
            env.pop(k, None)
    if extra:
        env.update({k: v for k, v in extra.items()
                    if not any(t in k.upper() for t in ("KEY", "SECRET", "TOKEN"))})
    return env


class Executor:
    """Runs commands and Python inside a workspace with limits and guard rails."""

    def __init__(self, workspace: Workspace):
        self.ws = workspace

    # --------------------------------------------------------------- guards
    def guard_command(self, command: str) -> None:
        low = command.lower()
        for frag in settings.security.blocked_command_fragments:
            if frag.lower() in low:
                raise SandboxViolation(f"command blocked by policy (matched {frag!r})")
        if len(command) > 8000:
            raise SandboxViolation("command too long")

    def is_destructive(self, command: str) -> bool:
        low = command.lower()
        return any(t in low for t in ("rm ", "rmdir", "shred", "> /dev/sd", "mkfs",
                                      "drop table", "truncate", "git reset --hard",
                                      "git clean -fd", "pip uninstall"))

    # ------------------------------------------------------------ execution
    def run(self, command: str, cwd: str = ".", timeout: int | None = None,
            allow_destructive: bool = False) -> ExecResult:
        self.guard_command(command)
        if not allow_destructive and self.is_destructive(command):
            raise SandboxViolation(
                "this command is destructive and requires explicit human approval")
        timeout = min(timeout or settings.limits.max_command_seconds, 900)
        workdir = self.ws.path(cwd) if cwd not in (".", "") else self.ws.root
        start = time.time()
        env = pinned_env(self._python_bin())
        try:
            proc = subprocess.Popen(
                ["/bin/bash", "-c", command],
                cwd=str(workdir), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=env, preexec_fn=lambda: _limits(
                    settings.limits.subprocess_memory_mb,
                    timeout + 5, settings.limits.subprocess_file_mb),
                start_new_session=True, text=True, errors="replace")
        except OSError as e:
            return ExecResult(False, 127, "", f"failed to start process: {e}", 0.0,
                              command=command, cwd=str(workdir))
        timed_out = False
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                proc.kill()
            out, err = proc.communicate()
        duration = time.time() - start
        result = ExecResult(
            ok=(proc.returncode == 0 and not timed_out),
            exit_code=proc.returncode if proc.returncode is not None else -9,
            stdout=clamp_text(out or ""), stderr=clamp_text(err or ""),
            duration=duration, timed_out=timed_out,
            command=command, cwd=str(workdir))
        log.info("exec[%s] rc=%s %.2fs %s", self.ws.project_id, result.exit_code,
                 duration, command[:120])
        return result

    def run_python(self, code: str | None = None, file: str | None = None,
                   args: Iterable[str] = (), timeout: int | None = None) -> ExecResult:
        python = self._python_bin()
        if file:
            cmd = " ".join([f'"{python}"', f'"{file}"', *[f'"{a}"' for a in args]])
        else:
            script = f".kairo_exec_{new_id()[:8]}.py"
            self.ws.write(script, code or "")
            cmd = f'"{python}" "{script}"'
        try:
            return self.run(cmd, timeout=timeout)
        finally:
            if not file:
                try:
                    self.ws.delete(script)
                except (OSError, FileNotFoundError):
                    pass

    def _python_bin(self) -> str:
        """A pinned interpreter: per-workspace venv when it exists, else the host venv."""
        venv = self.ws.root / ".venv" / "bin" / "python"
        if venv.exists():
            return str(venv)
        if os.environ.get("VIRTUAL_ENV"):
            cand = Path(os.environ["VIRTUAL_ENV"]) / "bin" / "python"
            if cand.exists():
                return str(cand)
        return MAIN_PY

    def ensure_venv(self) -> ExecResult:
        """Create a project-local venv so dependency installs never pollute KAIRO."""
        venv = self.ws.root / ".venv"
        if venv.exists():
            return ExecResult(True, 0, f"venv already present at {venv}", "", 0.0)
        return self.run(f'"{sys.executable}" -m venv .venv', timeout=300)


def find_free_port(start: int = 8100, end: int = 8999) -> int:
    import socket
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port in preview range")
