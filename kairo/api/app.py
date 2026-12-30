"""KAIRO 7.1 HTTP API + application server.

Single-process FastAPI app that serves the product UI, streams agent events over
SSE, proxies live previews and exposes the lab. Designed for a 2 vCPU sandbox:
blocking work (tools, model inference) runs on worker threads and is fed to the
event loop through queues, so the UI never stalls a request.
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import psutil
from fastapi import (Depends, FastAPI, File, HTTPException, Request, Response,
                     UploadFile)
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                               PlainTextResponse, StreamingResponse)
from pydantic import BaseModel, Field

from ..brain.approvals import broker
from ..brain.intent import detect
from ..brain.orchestrator import orchestrator
from ..config import (CEO, ORG, PRODUCT_NAME, PRODUCT_TAGLINE, VERSION, settings)
from ..core.registry import registry
from ..memory.store import store
from ..runtime.preview import previews
from ..runtime.sandbox import Executor, Workspace
from ..runtime.tools.base import registry as tool_registry
from ..runtime.tools.project import read_meta
from ..util import audit, clamp_text, get_logger, human_bytes, now_iso, safe_relpath
from .auth import (COOKIE_NAME, bootstrap_owner, check_rate, cookie_policy, current_user,
                   issue_session, logout, try_user)

log = get_logger("kairo.api")

# Monotonic, not wall-clock: sandbox time can jump and produce absurd uptimes.
APP_START = time.monotonic()
ACTIVE_TURNS: dict[str, threading.Event] = {}
TURN_LOCK = threading.Lock()

app = FastAPI(title=f"{PRODUCT_NAME} API", version=VERSION,
              description="Independent autonomous AI agent and development system. "
                          "Created by TAVEN STUDIOS.")


# --------------------------------------------------------------------- models
class LoginBody(BaseModel):
    api_key: str = Field(min_length=8, max_length=200)


class ConvBody(BaseModel):
    title: str = Field(default="New session", max_length=120)
    project_id: str = Field(default="", max_length=60)


class ChatBody(BaseModel):
    conversation_id: str = Field(min_length=3, max_length=60)
    text: str = Field(min_length=1, max_length=8000)
    mode: str = Field(default="agent", pattern="^(chat|agent)$")
    project_id: str = Field(default="", max_length=60)
    model_id: str = Field(default="", max_length=80)


class ProjectBody(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    kind: str = Field(default="", max_length=40)


class FileBody(BaseModel):
    path: str = Field(min_length=1, max_length=400)
    content: str = Field(default="", max_length=2_000_000)


class PreviewBody(BaseModel):
    command: str = Field(default="", max_length=600)


class DecisionBody(BaseModel):
    approved: bool


class MemoryBody(BaseModel):
    content: str = Field(min_length=2, max_length=4000)
    kind: str = Field(default="fact", pattern="^(fact|preference|decision|project)$")
    project_id: str = Field(default="", max_length=60)
    pinned: bool = False


class MemoryPatch(BaseModel):
    content: str | None = Field(default=None, max_length=4000)
    pinned: bool | None = None


class PrefBody(BaseModel):
    key: str = Field(min_length=1, max_length=80)
    value: str = Field(max_length=2000)


class TrainBody(BaseModel):
    preset: str = Field(default="nano-1", max_length=30)
    steps: int = Field(default=200, ge=1, le=4000)
    mode: str = Field(default="full", pattern="^(full|lora)$")


class EvalBody(BaseModel):
    suite: str = Field(default="core", pattern="^(core|all)$")
    model_id: str = Field(default="", max_length=80)


class ToolBody(BaseModel):
    tool: str = Field(min_length=2, max_length=60)
    args: dict = Field(default_factory=dict)
    project_id: str = Field(min_length=1, max_length=60)


# ----------------------------------------------------------------- middleware
@app.middleware("http")
async def security_and_rate(request: Request, call_next):
    if request.url.path.startswith("/api/") and request.url.path not in (
            "/api/health", "/api/auth/login"):
        user = try_user(request)
        identity = user["id"] if user else (request.client.host if request.client else "anon")
        try:
            check_rate(request, identity)
        except HTTPException as e:
            return JSONResponse({"detail": e.detail}, status_code=e.status_code,
                                headers=e.headers)
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if not request.url.path.startswith("/api/preview/"):
        # Preview responses must stay embeddable; the product shell is locked down.
        response.headers.setdefault(
            "X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; connect-src 'self'; frame-src 'self'; "
            "font-src 'self' data:; base-uri 'none'; form-action 'self'")
    return response


# ------------------------------------------------------------------- helpers
def _user_or_401(request: Request) -> dict:
    return current_user(request)


def _own_project(project_id: str, user: dict) -> dict:
    proj = store.get_project(project_id, user["id"])
    if not proj:
        raise HTTPException(404, "project not found")
    return proj


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


def sse_stream(producer, cancel_key: str, user: dict) -> Iterator[str]:
    """Runs a *blocking* event generator on a worker thread and yields SSE frames."""
    q: queue.Queue = queue.Queue(maxsize=512)
    with TURN_LOCK:
        cancel = ACTIVE_TURNS.get(cancel_key) or threading.Event()
        ACTIVE_TURNS[cancel_key] = cancel
    sentinel = object()

    def worker() -> None:
        try:
            for ev in producer:
                if cancel.is_set():
                    q.put({"type": "cancelled"})
                    break
                q.put(ev)
        except Exception as e:
            log.exception("turn failed")
            q.put({"type": "error", "message": f"{e.__class__.__name__}: {e}"})
        finally:
            q.put(sentinel)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        yield _sse({"type": "open", "ts": now_iso()})
        while True:
            try:
                item = q.get(timeout=1.0)
            except queue.Empty:
                if cancel.is_set():
                    yield _sse({"type": "cancelled"})
                    break
                yield ": keep-alive\n\n"
                continue
            if item is sentinel:
                break
            yield _sse(item)
        yield _sse({"type": "done"})
    finally:
        with TURN_LOCK:
            ACTIVE_TURNS.pop(cancel_key, None)


# --------------------------------------------------------------------- pages
# No build step means no content hashes, so the browser must revalidate on every load;
# otherwise a fixed client can stay hidden behind a heuristically cached copy.
_NO_CACHE = {"Cache-Control": "no-cache, must-revalidate"}


@app.get("/", response_class=HTMLResponse)
def index() -> Response:
    page = settings.paths.web / "index.html"
    if not page.exists():
        return HTMLResponse("<h1>KAIRO UI missing</h1>", status_code=500)
    return HTMLResponse(page.read_text(encoding="utf-8"), headers=_NO_CACHE)


@app.get("/app.js")
def app_js() -> Response:
    p = settings.paths.web / "app.js"
    return Response(p.read_text(encoding="utf-8") if p.exists() else "",
                    media_type="application/javascript", headers=_NO_CACHE)


@app.get("/styles.css")
def styles() -> Response:
    p = settings.paths.web / "styles.css"
    return Response(p.read_text(encoding="utf-8") if p.exists() else "",
                    media_type="text/css", headers=_NO_CACHE)


@app.get("/manifest.webmanifest")
def manifest() -> Response:
    return JSONResponse({
        "name": f"{PRODUCT_NAME} — {PRODUCT_TAGLINE}", "short_name": "KAIRO",
        "start_url": "/", "display": "standalone", "background_color": "#080a0d",
        "theme_color": "#0b0f14",
        "description": f"{PRODUCT_NAME} by {ORG}. CEO: {CEO}."})


# ------------------------------------------------------------------- identity
def auth_mode() -> str:
    """'key' = owner key required, 'open' = no sign-in (local demo only)."""
    return "key" if settings.security.require_auth else "open"


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "product": PRODUCT_NAME, "version": VERSION,
            "org": ORG, "uptime": round(time.monotonic() - APP_START, 1),
            "active_model": registry.active_id, "tier": registry.active_tier(),
            "auth": auth_mode()}


@app.post("/api/auth/login")
def login(body: LoginBody, request: Request, response: Response) -> dict:
    user = store.user_by_key(body.api_key.strip())
    if not user:
        audit("auth.login_failed", actor="anonymous", reason="bad key")
        raise HTTPException(401, "invalid API key")
    token, cookie = issue_session(user)
    response.set_cookie(cookie, token, httponly=True, max_age=14 * 86400,
                        path="/", **cookie_policy(request))
    audit("auth.login", actor=user["id"])
    # The token is also returned so the client can authenticate with a bearer header
    # when the browser refuses the cookie (third-party iframe / strict privacy mode).
    return {"ok": True, "token": token,
            "user": {"id": user["id"], "name": user["name"], "role": user["role"]}}


@app.post("/api/auth/logout")
def logout_route(request: Request, response: Response) -> dict:
    token = request.cookies.get(COOKIE_NAME, "")
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
    logout(token)
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/api/session")
def session(request: Request) -> dict:
    user = _user_or_401(request)
    info = registry.get()
    return {
        "auth": auth_mode(),
        "product": {"name": PRODUCT_NAME, "tagline": PRODUCT_TAGLINE, "org": ORG,
                    "ceo": CEO, "version": VERSION},
        "user": {"id": user["id"], "name": user["name"], "role": user["role"]},
        "active_model": registry.active_id,
        "model": info.info.public(),
        "models": registry.list(),
        "capable_available": registry.capable_available(),
        "tier": info.info.tier,
        "limits": {"max_steps": settings.limits.max_agent_steps,
                   "cmd_timeout": settings.limits.max_command_seconds,
                   "rate_limit": settings.limits.rate_limit_per_minute},
        "tools": len(tool_registry.list()),
        "prefs": store.get_prefs(user["id"]),
    }


# --------------------------------------------------------------------- models
@app.get("/api/models")
def models(request: Request) -> dict:
    _user_or_401(request)
    return registry.details()


@app.get("/api/models/health")
def models_health(request: Request, model_id: str = "", force: bool = False) -> dict:
    _user_or_401(request)
    return registry.health(model_id or None, force=force)


class AttachBody(BaseModel):
    base_url: str
    model_name: str
    api_key: str = ""
    label: str = ""
    context: int = 32768


@app.post("/api/models/attach")
def models_attach(request: Request, body: AttachBody) -> dict:
    """Attach a self-hosted OpenAI-compatible endpoint at runtime (no restart)."""
    user = _user_or_401(request)
    try:
        out = registry.attach_hosted(body.base_url, body.model_name, body.api_key,
                                     body.label, body.context, created_by=user["id"])
    except Exception as e:
        raise HTTPException(400, str(e))
    audit("model.attach", actor=user["id"], url=body.base_url, model=body.model_name)
    return out


@app.post("/api/models/rescan")
def models_rescan(request: Request) -> dict:
    """Pick up GGUF files dropped into models/ or uploads/ without a restart."""
    user = _user_or_401(request)
    out = registry.rescan()
    audit("model.rescan", actor=user["id"], models=len(out["models"]))
    return out


@app.post("/api/models/{model_id}/verify")
def models_verify(model_id: str, request: Request) -> dict:
    """Run the capability battery and store the verdict. Never assumed, always measured."""
    user = _user_or_401(request)
    try:
        report = registry.verify(model_id)
    except Exception as e:
        raise HTTPException(400, str(e))
    audit("model.verify", actor=user["id"], model=model_id,
          verdict=report["verdict"], score=report["score"])
    return report


@app.get("/api/models/{model_id}/verification")
def models_verification(model_id: str, request: Request) -> dict:
    _user_or_401(request)
    record = store.latest_verification(model_id)
    if not record:
        return {"model": model_id, "verified": False,
                "detail": "no verification has been run for this model"}
    return {"model": model_id, "verified": True, **record}


@app.delete("/api/models/{model_id}")
def models_delete(model_id: str, request: Request) -> dict:
    user = _user_or_401(request)
    try:
        out = registry.forget(model_id)
    except Exception as e:
        raise HTTPException(400, str(e))
    audit("model.detach", actor=user["id"], model=model_id)
    return out


@app.post("/api/models/active")
def set_model(request: Request, model_id: str) -> dict:
    user = _user_or_401(request)
    try:
        info = registry.set_active(model_id)
    except Exception as e:
        raise HTTPException(400, str(e))
    audit("model.switch", actor=user["id"], model=model_id)
    return {"ok": True, "model": info}


# -------------------------------------------------------------- conversations
@app.get("/api/conversations")
def conversations(request: Request) -> dict:
    user = _user_or_401(request)
    return {"conversations": store.list_conversations(user["id"])}


@app.post("/api/conversations")
def new_conversation(request: Request, body: ConvBody) -> dict:
    user = _user_or_401(request)
    return store.create_conversation(user["id"], body.title, body.project_id or None)


@app.get("/api/conversations/{cid}/messages")
def messages(cid: str, request: Request) -> dict:
    user = _user_or_401(request)
    if store.conversation_owner(cid) != user["id"]:
        raise HTTPException(404, "conversation not found")
    return {"messages": store.messages(cid)}


@app.patch("/api/conversations/{cid}")
def rename(cid: str, request: Request, title: str) -> dict:
    user = _user_or_401(request)
    store.rename_conversation(cid, title, user["id"])
    return {"ok": True}


@app.delete("/api/conversations/{cid}")
def delete_conv(cid: str, request: Request) -> dict:
    user = _user_or_401(request)
    try:
        store.delete_conversation(cid, user["id"])
    except PermissionError as e:
        raise HTTPException(403, str(e))
    audit("conversation.delete", actor=user["id"], conversation=cid)
    return {"ok": True}


# ----------------------------------------------------------------- chat / agent
@app.post("/api/chat")
def chat(body: ChatBody, request: Request) -> StreamingResponse:
    user = _user_or_401(request)
    if store.conversation_owner(body.conversation_id) != user["id"]:
        raise HTTPException(404, "conversation not found")
    project_id = body.project_id or ""
    if project_id:
        _own_project(project_id, user)
    model_id = body.model_id or None

    if body.mode == "agent":
        if not project_id:
            # Agent mode needs a workspace: create/attach one transparently.
            intent = detect(body.text)
            name = intent.title or "KAIRO Project"
            proj = store.create_project(user["id"], name, intent.project_kind)
            project_id = proj["id"]
            Workspace(project_id).root.mkdir(parents=True, exist_ok=True)
            store.touch_project(project_id, user["id"])
        cancel = threading.Event()
        with TURN_LOCK:
            ACTIVE_TURNS[body.conversation_id] = cancel

        def agent_producer():
            yield from orchestrator.agent(user, body.conversation_id, body.text,
                                          project_id, model_id=model_id,
                                          cancel_event=cancel)

        gen = sse_stream(agent_producer(), body.conversation_id, user)
        return StreamingResponse(gen, media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    producer = orchestrator.chat(user, body.conversation_id, body.text, model_id=model_id,
                                 project_id=project_id)
    gen = sse_stream(producer, body.conversation_id, user)
    return StreamingResponse(gen, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ------------------------------------------------------------------- projects
@app.get("/api/projects")
def projects(request: Request) -> dict:
    user = _user_or_401(request)
    out = []
    for p in store.list_projects(user["id"]):
        ws = Workspace(p["id"])
        meta = read_meta(ws)
        st = previews.status(p["id"])
        out.append({**p, "title": meta.get("title", p["name"]),
                    "stack": meta.get("stack", ""), "kind": meta.get("kind", p["kind"]),
                    "preview": st["status"] if st else "stopped",
                    "files": len([e for e in ws.tree() if e["type"] == "file"]),
                    "bytes": ws.disk_usage()})
    return {"projects": out}


@app.post("/api/projects")
def create_project(request: Request, body: ProjectBody) -> dict:
    user = _user_or_401(request)
    proj = store.create_project(user["id"], body.name, body.kind)
    ws = Workspace(proj["id"])
    (ws.root / "README.md").write_text(
        f"# {body.name}\n\nCreated in {PRODUCT_NAME} by {ORG}.\n\n"
        "Ask KAIRO to build something here, or scaffold a project in Agent mode.\n")
    audit("project.create", actor=user["id"], project=proj["id"])
    return {**proj, "workspace": str(ws.root)}


@app.get("/api/projects/{project_id}")
def project_detail(project_id: str, request: Request) -> dict:
    user = _user_or_401(request)
    proj = _own_project(project_id, user)
    ws = Workspace(project_id)
    meta = read_meta(ws)
    st = previews.status(project_id)
    return {"project": proj, "meta": meta, "tree": ws.tree(),
            "bytes": ws.disk_usage(), "preview": st,
            "git": ws.exists(".git")}


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str, request: Request) -> dict:
    user = _user_or_401(request)
    _own_project(project_id, user)
    if not broker.request("project.delete", f"delete project {project_id} and all its files",
                          user["id"], project_id, emit=None):
        raise HTTPException(403, "approval denied or timed out")
    st = previews.status(project_id)
    if st:
        previews.stop(st["id"])
    shutil.rmtree(Workspace(project_id).root, ignore_errors=True)
    store.delete_project(project_id, user["id"])
    audit("project.delete", actor=user["id"], project=project_id)
    return {"ok": True}


@app.get("/api/projects/{project_id}/file")
def read_file(project_id: str, path: str, request: Request) -> dict:
    user = _user_or_401(request)
    _own_project(project_id, user)
    ws = Workspace(project_id)
    try:
        content = ws.read(path)
    except (FileNotFoundError, PermissionError) as e:
        raise HTTPException(404, str(e))
    return {"path": path, "content": content}


@app.put("/api/projects/{project_id}/file")
def write_file(project_id: str, body: FileBody, request: Request) -> dict:
    user = _user_or_401(request)
    _own_project(project_id, user)
    ws = Workspace(project_id)
    try:
        info = ws.write(body.path, body.content)
    except (ValueError, PermissionError) as e:
        raise HTTPException(400, str(e))
    audit("project.file_write", actor=user["id"], project=project_id, path=body.path)
    return {"ok": True, **info}


@app.get("/api/projects/{project_id}/export")
def export_project(project_id: str, request: Request) -> FileResponse:
    user = _user_or_401(request)
    _own_project(project_id, user)
    from ..runtime.tools.project import ProjectExport
    from ..runtime.tools.base import ToolContext
    ws = Workspace(project_id)
    ctx = ToolContext(user_id=user["id"], project_id=project_id, workspace=ws,
                      executor=Executor(ws))
    res = ProjectExport().run(ctx)
    path = settings.paths.exports / res.data["archive"]
    return FileResponse(path, filename=path.name, media_type="application/zip")


@app.post("/api/projects/{project_id}/preview/start")
def preview_start(project_id: str, body: PreviewBody, request: Request) -> dict:
    user = _user_or_401(request)
    _own_project(project_id, user)
    ws = Workspace(project_id)
    cmd = body.command or read_meta(ws).get("run_command", "")
    if not cmd:
        raise HTTPException(400, "no run command known for this project")
    res = previews.start(project_id, cmd, ws.root)
    audit("preview.start", actor=user["id"], project=project_id, status=res.get("status"))
    return res


@app.post("/api/projects/{project_id}/preview/stop")
def preview_stop(project_id: str, request: Request) -> dict:
    user = _user_or_401(request)
    _own_project(project_id, user)
    st = previews.status(project_id)
    if not st:
        return {"ok": True, "status": "stopped"}
    return previews.stop(st["id"])


@app.get("/api/projects/{project_id}/preview/status")
def preview_status(project_id: str, request: Request) -> dict:
    user = _user_or_401(request)
    _own_project(project_id, user)
    return previews.status(project_id) or {"status": "stopped"}


@app.get("/api/projects/{project_id}/preview/logs")
def preview_logs(project_id: str, request: Request, lines: int = 150) -> dict:
    user = _user_or_401(request)
    _own_project(project_id, user)
    return {"log": previews.logs(project_id, lines)}


@app.api_route("/api/preview/{project_id}/{path:path}",
               methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
async def preview_proxy(project_id: str, path: str, request: Request) -> Response:
    """Reverse-proxy a project's dev server on KAIRO's own origin (cookie-authenticated)."""
    user = try_user(request)
    if not user:
        return Response("<h3>Sign in to KAIRO to view this preview.</h3>", status_code=401,
                        media_type="text/html")
    if not store.get_project(project_id, user["id"]) and store.get_project(project_id, user["id"]) is None:
        # project may have been auto-created for an agent turn; still verify ownership
        if store.get_project(project_id, user["id"]) is None:
            return Response("<h3>Project not found.</h3>", status_code=404, media_type="text/html")
    body = await request.body() if request.method in ("POST", "PUT", "PATCH") else None
    status, headers, data = previews.proxy(
        project_id, path or "", method=request.method,
        body=body, headers={k: v for k, v in request.headers.items()})
    return Response(content=data, status_code=status, headers=headers)


# ----------------------------------------------------------------- approvals
@app.get("/api/approvals")
def approvals(request: Request) -> dict:
    user = _user_or_401(request)
    return {"pending": [a for a in broker.pending() if a["user_id"] == user["id"]]}


@app.post("/api/approvals/{approval_id}")
def decide(approval_id: str, body: DecisionBody, request: Request) -> dict:
    user = _user_or_401(request)
    ok = broker.resolve(approval_id, body.approved)
    if not ok:
        raise HTTPException(404, "approval request not found or already resolved")
    audit("approval.decide", actor=user["id"], request=approval_id,
          decision="approved" if body.approved else "denied")
    return {"ok": True, "decision": "approved" if body.approved else "denied"}


# -------------------------------------------------------------------- memory
@app.get("/api/memory")
def memory(request: Request, project_id: str = "") -> dict:
    user = _user_or_401(request)
    return {"memories": store.list_memories(user["id"], project_id or None),
            "backend": "sqlite + hashed-feature embeddings"}


@app.post("/api/memory")
def add_memory(body: MemoryBody, request: Request) -> dict:
    user = _user_or_401(request)
    try:
        return store.add_memory(user["id"], body.content, body.kind,
                                body.project_id or None, "user", body.pinned)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.patch("/api/memory/{memory_id}")
def patch_memory(memory_id: str, body: MemoryPatch, request: Request) -> dict:
    user = _user_or_401(request)
    try:
        store.update_memory(memory_id, user["id"], body.content, body.pinned)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.delete("/api/memory/{memory_id}")
def del_memory(memory_id: str, request: Request) -> dict:
    user = _user_or_401(request)
    ok = store.delete_memory(memory_id, user["id"])
    audit("memory.delete", actor=user["id"], memory=memory_id)
    if not ok:
        raise HTTPException(404, "memory not found")
    return {"ok": True}


@app.delete("/api/memory")
def del_all_memory(request: Request) -> dict:
    user = _user_or_401(request)
    n = store.delete_all_memories(user["id"])
    audit("memory.delete_all", actor=user["id"], count=n)
    return {"ok": True, "deleted": n}


@app.get("/api/memory/search")
def mem_search(request: Request, q: str, project_id: str = "") -> dict:
    user = _user_or_401(request)
    return {"results": store.search_memories(user["id"], q, project_id or None)}


@app.post("/api/prefs")
def set_pref(body: PrefBody, request: Request) -> dict:
    user = _user_or_401(request)
    try:
        store.set_pref(user["id"], body.key, body.value)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "prefs": store.get_prefs(user["id"])}


# --------------------------------------------------------------------- tools
@app.get("/api/tools")
def tools(request: Request) -> dict:
    _user_or_401(request)
    return {"tools": tool_registry.list(), "categories": tool_registry.by_category()}


@app.post("/api/tools/invoke")
def invoke_tool(body: ToolBody, request: Request) -> dict:
    """Direct tool invocation (used by the workspace console and the test suite)."""
    user = _user_or_401(request)
    _own_project(body.project_id, user)
    ws = Workspace(body.project_id)
    from ..runtime.tools.base import ToolContext
    ctx = ToolContext(user_id=user["id"], project_id=body.project_id, workspace=ws,
                      executor=Executor(ws),
                      approve=lambda a, d: broker.request(a, d, user["id"], body.project_id))
    try:
        tool = tool_registry.get(body.tool)
    except Exception as e:
        raise HTTPException(404, str(e))
    res = tool.invoke(ctx, body.args)
    audit("tool.invoke", actor=user["id"], tool=body.tool, ok=res.ok,
          project=body.project_id)
    return res.as_dict()


# ----------------------------------------------------------------------- lab
LAB_JOBS: dict[str, dict] = {}


@app.get("/api/lab/status")
def lab_status(request: Request) -> dict:
    _user_or_401(request)
    nano_dir = settings.paths.models / "nano-1"
    meta = {}
    mp = nano_dir / "model.npz.json"
    if mp.exists():
        try:
            meta = json.loads(mp.read_text())
        except json.JSONDecodeError:
            meta = {}
    runs = sorted(settings.paths.data.glob("run_*.json"), reverse=True)[:12]
    return {
        "checkpoint": {"exists": (nano_dir / "model.npz").exists(),
                       "path": str(nano_dir / "model.npz"), "meta": meta},
        "runs": [json.loads(p.read_text()) for p in runs],
        "jobs": list(LAB_JOBS.values())[-6:],
        "benchmarks": store.list_benchmarks(20),
        "corpus": json.loads((Path("corpus") / "manifest.json").read_text())
                  if (Path("corpus") / "manifest.json").exists() else {},
    }


@app.post("/api/lab/train")
def lab_train(body: TrainBody, request: Request) -> dict:
    user = _user_or_401(request)
    import subprocess, sys
    job_id = f"job_{int(time.time())}"
    cmd = [sys.executable, "-m", "kairo.lab.train", "--preset", body.preset,
           "--steps", str(body.steps), "--mode", body.mode]
    log_path = settings.paths.logs / f"{job_id}.log"
    fh = log_path.open("wb")
    proc = subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parents[2]),
                            stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    LAB_JOBS[job_id] = {"id": job_id, "command": " ".join(cmd[1:]), "pid": proc.pid,
                        "started": now_iso(), "log": str(log_path),
                        "status": "running", "_proc": proc, "_fh": fh,
                        "user": user["id"]}
    audit("lab.train.start", actor=user["id"], job=job_id, preset=body.preset)
    return {"job_id": job_id, "log": str(log_path), "status": "running",
            "note": "Training runs as a real subprocess; metrics stream to the job log."}


@app.get("/api/lab/jobs/{job_id}")
def lab_job(job_id: str, request: Request) -> dict:
    _user_or_401(request)
    job = LAB_JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    proc = job.get("_proc")
    if proc and proc.poll() is not None:
        job["status"] = "finished" if proc.returncode == 0 else "failed"
        job["exit_code"] = proc.returncode
        if job.get("_fh") and not job["_fh"].closed:
            job["_fh"].close()
    tail = ""
    try:
        lines = Path(job["log"]).read_text(errors="replace").splitlines()
        tail = "\n".join(lines[-14:])
    except OSError:
        pass
    return {k: v for k, v in job.items() if not k.startswith("_")} | {"tail": tail}


@app.post("/api/lab/eval")
def lab_eval(body: EvalBody, request: Request) -> dict:
    user = _user_or_401(request)
    from ..lab.eval import run_suite
    try:
        result = run_suite(body.suite, model_id=body.model_id or registry.active_id)
    except Exception as e:
        raise HTTPException(500, f"evaluation failed: {e}")
    audit("lab.eval", actor=user["id"], suite=body.suite, model=result.get("model_id"))
    return result


@app.get("/api/lab/benchmarks")
def benchmarks(request: Request) -> dict:
    _user_or_401(request)
    return {"benchmarks": store.list_benchmarks(40)}


# -------------------------------------------------------------------- system
@app.get("/api/system")
def system(request: Request) -> dict:
    _user_or_401(request)
    vm = psutil.virtual_memory()
    du = shutil.disk_usage(settings.paths.root)
    gpu = Path("/dev/nvidia0").exists() or bool(shutil.which("nvidia-smi"))
    optional = {}
    for mod in ("llama_cpp", "torch", "transformers", "peft"):
        try:
            __import__(mod)
            optional[mod] = True
        except ImportError:
            optional[mod] = False
    return {
        "host": {"cpu_count": os.cpu_count(), "load_1m": os.getloadavg()[0],
                 "ram_total": human_bytes(vm.total), "ram_used": human_bytes(vm.used),
                 "ram_percent": vm.percent, "disk_total": human_bytes(du.total),
                 "disk_free": human_bytes(du.free), "gpu": gpu,
                 "platform": os.uname().sysname + " " + os.uname().machine},
        "runtime": {"python": os.sys.version.split()[0], "product": PRODUCT_NAME,
                    "version": VERSION, "uptime": round(time.monotonic() - APP_START, 1),
                    "optional_dependencies": optional},
        "models": registry.list(), "active_model": registry.active_id,
        "network_policy": {"shell": settings.security.allow_shell,
                           "network_tools": settings.security.allow_network_tools,
                           "auth_required": settings.security.require_auth},
        "limits": settings.limits.__dict__,
        "previews": previews.list(),
    }


@app.get("/api/plans")
def plans(request: Request) -> dict:
    user = _user_or_401(request)
    return {"plans": store.list_plans(user["id"])}


@app.get("/api/plans/{plan_id}")
def plan_detail(plan_id: str, request: Request) -> dict:
    user = _user_or_401(request)
    p = store.get_plan(plan_id, user["id"])
    if not p:
        raise HTTPException(404, "plan not found")
    return p


@app.get("/api/audit")
def audit_tail(request: Request, lines: int = 100) -> dict:
    user = _user_or_401(request)
    if user.get("role") != "owner":
        raise HTTPException(403, "owner role required")
    path = settings.paths.logs / "audit.jsonl"
    if not path.exists():
        return {"events": []}
    raw = path.read_text(errors="replace").splitlines()[-lines:]
    events = []
    for line in raw:
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return {"events": events}


# ------------------------------------------------------------------ lifecycle
@app.on_event("startup")
def startup() -> None:
    settings.paths.ensure()
    if not (settings.paths.data / "bootstrap_key.txt").exists():
        bootstrap_owner()
    if settings.openai_compat_endpoint:
        h = registry.health(force=True)
        log.info("attached endpoint health: %s", h)
    log.info("%s %s ready — model=%s tier=%s", PRODUCT_NAME, VERSION,
             registry.active_id, registry.active_tier())


@app.on_event("shutdown")
def shutdown() -> None:
    previews.stop_all()
    for job in LAB_JOBS.values():
        if job.get("_fh") and not job["_fh"].closed:
            job["_fh"].close()
    log.info("KAIRO shut down cleanly")
