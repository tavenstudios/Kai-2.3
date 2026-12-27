"""Live preview engine: real dev servers, real ports, real proxying.

KAIRO starts the user's application as a child process bound to 0.0.0.0 on a free
port, waits for the port to accept connections, and exposes it to the browser
through a reverse proxy on KAIRO's own origin (/api/preview/{project}/{path}).
Proxying (instead of pointing the iframe at a raw port) is what makes previews work
inside the sandbox's single-origin HTTPS preview domain, and it lets KAIRO strip
frame-blocking headers and inject an error overlay.

A preview is only reported as "running" when the TCP port actually accepts a
connection. No fake screenshots, no optimistic statuses.
"""
from __future__ import annotations

import re
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import httpx

from ..config import settings
from ..util import get_logger, new_id
from .sandbox import Executor, Workspace, find_free_port, pinned_env

log = get_logger("kairo.runtime.preview")


@dataclass
class PreviewProcess:
    id: str
    project_id: str
    command: str
    port: int
    proc: subprocess.Popen | None
    started_at: float
    status: str = "starting"          # starting | running | failed | stopped
    log_path: str = ""
    error: str = ""
    restart_count: int = 0
    _log_bytes: int = 0

    def public(self) -> dict:
        return {
            "id": self.id, "project_id": self.project_id, "command": self.command,
            "port": self.port, "status": self.status,
            "uptime": round(time.time() - self.started_at, 1),
            "url": f"/api/preview/{self.project_id}/",
            "error": self.error, "restart_count": self.restart_count,
            "log_path": self.log_path,
        }


class PreviewManager:
    def __init__(self) -> None:
        self._procs: dict[str, PreviewProcess] = {}
        self._lock = threading.RLock()

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def port_open(port: int, host: str = "127.0.0.1") -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.4)
            return s.connect_ex((host, port)) == 0

    # -------------------------------------------------------------------- start
    def start(self, project_id: str, command: str, workspace_root: Path,
              timeout: float = 30.0, ready_path: str = "/") -> dict:
        with self._lock:
            running = [p for p in self._procs.values()
                       if p.project_id == project_id and p.status == "running"]
            if running:
                return running[0].public()
            running = [p for p in self._procs.values() if p.status == "running"]
            if len(running) >= settings.limits.max_concurrent_servers:
                # Evict the least-recently-started preview rather than failing the turn.
                victim = min(running, key=lambda p: p.started_at)
                log.info("preview capacity reached; evicting %s", victim.project_id)
                self.stop(victim.id)
            port = find_free_port()
            log_dir = settings.paths.logs / "previews"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{project_id}-{port}.log"
            # Rewrite the common dev-server patterns so they bind publicly and use our port.
            cmd = self._portify(command, port, workspace_root)
            venv_py = workspace_root / ".venv" / "bin" / "python"
            if venv_py.exists():
                py_bin = str(venv_py)
            else:
                from ..config import ROOT
                cand = ROOT / ".venv" / "bin" / "python"
                py_bin = str(cand) if cand.exists() else "python3"
            env = pinned_env(py_bin, {"PORT": str(port), "HOST": "0.0.0.0"})
            logf = open(log_path, "wb")
            try:
                proc = subprocess.Popen(
                    ["/bin/bash", "-c", cmd], cwd=str(workspace_root),
                    stdout=logf, stderr=subprocess.STDOUT, env=env,
                    start_new_session=True)
            except OSError as e:
                logf.close()
                return {"id": new_id("prv_"), "project_id": project_id, "status": "failed",
                        "error": f"could not launch: {e}", "command": cmd, "port": port,
                        "url": f"/api/preview/{project_id}/", "uptime": 0}
            pp = PreviewProcess(id=new_id("prv_"), project_id=project_id, command=cmd,
                                port=port, proc=proc, started_at=time.time(),
                                log_path=str(log_path))
            self._procs[pp.id] = pp
            self._procs[project_id] = pp  # index by project for quick lookup

        # Wait for readiness outside the lock so other requests keep flowing.
        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                pp.status = "failed"
                pp.error = self._tail_log(pp)[-600:] or "process exited before binding a port"
                logf.close()
                return pp.public()
            if self.port_open(port):
                pp.status = "running"
                logf.close()
                log.info("preview %s up on :%d", project_id, port)
                return pp.public()
            time.sleep(0.25)
        pp.status = "failed"
        pp.error = f"server did not open port {port} within {timeout:.0f}s"
        self.stop(pp.id)
        return pp.public()

    @staticmethod
    def _portify(command: str, port: int, root: Path) -> str:
        """Make common stacks honour KAIRO's assigned port and bind address."""
        c = command.strip()
        if "streamlit" in c:
            return f"{c} --server.port {port} --server.address 0.0.0.0 --server.headless true"
        if "flask" in c and "--port" not in c:
            return f"{c} --port {port} --host 0.0.0.0"
        if re.search(r"\buvicorn\b", c) and "--port" not in c:
            return c.replace("uvicorn ", "uvicorn ", 1) + f" --host 0.0.0.0 --port {port}"
        if re.search(r"\bhttp\.server\b", c):
            return f'cd "{root}" && python3 -m http.server {port} --bind 0.0.0.0'
        if re.search(r"\bnpm\b.*\b(start|run dev)\b", c):
            return f"PORT={port} HOST=0.0.0.0 {c}"
        if "vite" in c and "--port" not in c:
            return f"{c} --port {port} --host 0.0.0.0"
        return f"PORT={port} HOST=0.0.0.0 {c}"

    # --------------------------------------------------------------------- stop
    def stop(self, preview_id: str) -> dict:
        with self._lock:
            pp = self._procs.get(preview_id)
            if not pp:
                return {"ok": False, "error": "unknown preview"}
            if pp.proc and pp.proc.poll() is None:
                try:
                    import os, signal
                    os.killpg(os.getpgid(pp.proc.pid), signal.SIGTERM)
                    try:
                        pp.proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(os.getpgid(pp.proc.pid), signal.SIGKILL)
                except OSError:
                    pass
            pp.status = "stopped"
            self._procs.pop(preview_id, None)
            if self._procs.get(pp.project_id) is pp:
                self._procs.pop(pp.project_id, None)
            log.info("preview %s stopped", pp.project_id)
            return {"ok": True, "id": pp.id, "status": "stopped"}

    def restart(self, project_id: str, workspace_root: Path, command: str | None = None) -> dict:
        pp = self._procs.get(project_id)
        cmd = command or (pp.command if pp else "")
        count = (pp.restart_count + 1) if pp else 0
        if pp:
            self.stop(pp.id)
        if not cmd:
            return {"status": "failed", "error": "no command known for this project"}
        res = self.start(project_id, cmd, workspace_root)
        cur = self._procs.get(project_id)
        if cur:
            cur.restart_count = count
        return res

    # ------------------------------------------------------------------ status
    def status(self, project_id: str) -> dict | None:
        pp = self._procs.get(project_id)
        if not pp:
            return None
        if pp.proc and pp.proc.poll() is not None and pp.status == "running":
            pp.status = "failed"
            pp.error = self._tail_log(pp)[-400:] or "process exited"
        return pp.public()

    def list(self) -> list[dict]:
        seen, out = set(), []
        for pp in self._procs.values():
            if pp.id in seen or self._procs.get(pp.id) is not pp:
                continue
            seen.add(pp.id)
            out.append(pp.public())
        return out

    def logs(self, project_id: str, tail: int = 200) -> str:
        pp = self._procs.get(project_id)
        if not pp:
            return ""
        return "\n".join(self._tail_log(pp, tail))

    @staticmethod
    def _tail_log(pp: PreviewProcess, lines: int = 200) -> list[str]:
        try:
            p = Path(pp.log_path)
            if not p.exists():
                return []
            with p.open("rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - 64_000))
                data = f.read().decode("utf-8", "replace")
            return data.splitlines()[-lines:]
        except OSError:
            return []

    def stop_all(self) -> None:
        for pid in [k for k in self._procs if k.startswith("prv_")]:
            self.stop(pid)

    # ------------------------------------------------------------------ proxy
    def proxy(self, project_id: str, path: str, method: str = "GET",
              body: bytes | None = None, headers: dict | None = None) -> tuple[int, dict, bytes]:
        pp = self._procs.get(project_id)
        if not pp or pp.status != "running":
            return 503, {"content-type": "text/html; charset=utf-8"}, (
                b"<html><body style='font-family:system-ui;background:#0b0d10;color:#e8edf2;"
                b"padding:2rem'><h3>Preview is not running</h3>"
                b"<p>Start the application from the Preview panel; KAIRO only reports a "
                b"preview as live after the process actually binds its port.</p></body></html>")
        url = f"http://127.0.0.1:{pp.port}/{path.lstrip('/')}"
        fwd = {k: v for k, v in (headers or {}).items()
               if k.lower() not in {"host", "connection", "accept-encoding", "cookie"}}
        try:
            with httpx.Client(timeout=30.0, follow_redirects=False) as c:
                r = c.request(method, url, content=body, headers=fwd)
        except httpx.HTTPError as e:
            return 502, {"content-type": "text/html; charset=utf-8"}, (
                f"<html><body style='font-family:system-ui;background:#0b0d10;color:#e8edf2;"
                f"padding:2rem'><h3>Preview upstream error</h3><pre>{e}</pre></body></html>"
            ).encode()
        drop = {"content-security-policy", "x-frame-options", "content-encoding",
                "transfer-encoding", "content-length", "connection"}
        out_headers = {k: v for k, v in r.headers.items() if k.lower() not in drop}
        ctype = r.headers.get("content-type", "")
        data = r.content
        if "text/html" in ctype:
            # Rewrite root-absolute asset paths so they resolve under the proxy prefix.
            prefix = f"/api/preview/{project_id}"
            try:
                text = data.decode("utf-8", "replace")
                text = re.sub(r'(src|href)="/(?!/)', rf'\1="{prefix}/', text)
                data = text.encode("utf-8")
            except Exception:
                pass
        return r.status_code, out_headers, data


previews = PreviewManager()
