"""Portable memory: SQLite via Python's stdlib, one file, zero external services.

Tables: users, conversations, messages, memories (project/user facts), prefs,
events (audit mirror), artifacts, benchmarks, plans.

Design rules enforced here:
  * A memory row belongs to (user_id, project_id) and is never returned across users.
  * Secrets are rejected before storage (see `looks_secret`).
  * Deletion is real deletion, not a soft flag hidden from the UI.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..config import settings
from ..util import get_logger, new_id, now_iso, redact, short_hash

log = get_logger("kairo.memory")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'owner',
  api_key_hash TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL, last_seen TEXT
);
CREATE TABLE IF NOT EXISTS conversations (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL, project_id TEXT,
  title TEXT NOT NULL DEFAULT 'Untitled', created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL, archived INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL,
  content TEXT NOT NULL, meta TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, created_at);
CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL, project_id TEXT,
  kind TEXT NOT NULL, content TEXT NOT NULL, embedding TEXT NOT NULL,
  source TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  pinned INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_mem_user ON memories(user_id, project_id);
CREATE TABLE IF NOT EXISTS prefs (
  user_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
  PRIMARY KEY (user_id, key)
);
CREATE TABLE IF NOT EXISTS projects (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL, name TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_proj_user ON projects(user_id, updated_at);
CREATE TABLE IF NOT EXISTS plans (
  id TEXT PRIMARY KEY, conversation_id TEXT, project_id TEXT, user_id TEXT NOT NULL,
  goal TEXT NOT NULL, state TEXT NOT NULL, spec TEXT NOT NULL,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS benchmarks (
  id TEXT PRIMARY KEY, model_id TEXT NOT NULL, suite TEXT NOT NULL,
  score REAL NOT NULL, total REAL NOT NULL, detail TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attached_models (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL DEFAULT 'hosted',
  base_url TEXT NOT NULL, model_name TEXT NOT NULL, api_key TEXT NOT NULL DEFAULT '',
  label TEXT NOT NULL DEFAULT '', context INTEGER NOT NULL DEFAULT 32768,
  created_at TEXT NOT NULL, created_by TEXT
);
CREATE TABLE IF NOT EXISTS model_verifications (
  id TEXT PRIMARY KEY, model_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
  verdict TEXT NOT NULL, score REAL NOT NULL, passed INTEGER NOT NULL,
  detail TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_verif_model ON model_verifications(model_id, created_at);
CREATE TABLE IF NOT EXISTS events (
  id TEXT PRIMARY KEY, user_id TEXT, kind TEXT NOT NULL, payload TEXT NOT NULL,
  created_at TEXT NOT NULL
);
"""

SECRET_SHAPE = re.compile(
    r"(?i)(sk-[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?:password|passwd|api[_-]?key|secret|token)\s*[:=]\s*\S{6,})")


def looks_secret(text: str) -> bool:
    return bool(SECRET_SHAPE.search(text or ""))


class MemoryStore:
    def __init__(self, path: Path | None = None):
        settings.paths.ensure()
        self.path = Path(path or settings.paths.data / "kairo.db")
        self._local = threading.local()
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        if getattr(self._local, "conn", None) is None:
            self._local.conn = sqlite3.connect(self.path, timeout=10.0,
                                               check_same_thread=False)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA foreign_keys=ON")
        c: sqlite3.Connection = self._local.conn
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise

    # ------------------------------------------------------------------ users
    def create_user(self, name: str, api_key: str, role: str = "owner") -> dict:
        uid = new_id("usr_")
        with self.conn() as c:
            c.execute("INSERT INTO users(id,name,role,api_key_hash,created_at) VALUES(?,?,?,?,?)",
                      (uid, name, role, short_hash(api_key, 32), now_iso()))
        return {"id": uid, "name": name, "role": role}

    def user_by_key(self, api_key: str) -> dict | None:
        with self.conn() as c:
            row = c.execute("SELECT * FROM users WHERE api_key_hash=?",
                            (short_hash(api_key, 32),)).fetchone()
            if row:
                c.execute("UPDATE users SET last_seen=? WHERE id=?", (now_iso(), row["id"]))
                return dict(row)
        return None

    def count_users(self) -> int:
        with self.conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    # ---------------------------------------------------------- conversations
    def create_conversation(self, user_id: str, title: str = "New session",
                            project_id: str | None = None) -> dict:
        cid = new_id("cnv_")
        ts = now_iso()
        with self.conn() as c:
            c.execute("INSERT INTO conversations(id,user_id,project_id,title,created_at,updated_at)"
                      " VALUES(?,?,?,?,?,?)", (cid, user_id, project_id, title[:120], ts, ts))
        return {"id": cid, "title": title, "created_at": ts, "project_id": project_id}

    def list_conversations(self, user_id: str, limit: int = 50) -> list[dict]:
        with self.conn() as c:
            rows = c.execute(
                "SELECT id,title,project_id,created_at,updated_at FROM conversations"
                " WHERE user_id=? AND archived=0 ORDER BY updated_at DESC LIMIT ?",
                (user_id, limit)).fetchall()
            return [dict(r) for r in rows]

    def rename_conversation(self, cid: str, title: str, user_id: str) -> None:
        with self.conn() as c:
            c.execute("UPDATE conversations SET title=?, updated_at=? WHERE id=? AND user_id=?",
                      (title[:120], now_iso(), cid, user_id))

    def delete_conversation(self, cid: str, user_id: str) -> None:
        with self.conn() as c:
            own = c.execute("SELECT 1 FROM conversations WHERE id=? AND user_id=?",
                            (cid, user_id)).fetchone()
            if not own:
                raise PermissionError("conversation not owned by user")
            c.execute("DELETE FROM messages WHERE conversation_id=?", (cid,))
            c.execute("DELETE FROM conversations WHERE id=?", (cid,))

    def conversation_owner(self, cid: str) -> str | None:
        with self.conn() as c:
            row = c.execute("SELECT user_id FROM conversations WHERE id=?", (cid,)).fetchone()
            return row["user_id"] if row else None

    # --------------------------------------------------------------- messages
    def add_message(self, cid: str, role: str, content: str, meta: dict | None = None) -> dict:
        mid = new_id("msg_")
        ts = now_iso()
        safe = redact(content or "")
        with self.conn() as c:
            c.execute("INSERT INTO messages(id,conversation_id,role,content,meta,created_at)"
                      " VALUES(?,?,?,?,?,?)",
                      (mid, cid, role, safe, json.dumps(meta or {}), ts))
            c.execute("UPDATE conversations SET updated_at=? WHERE id=?", (ts, cid))
        return {"id": mid, "role": role, "content": safe, "created_at": ts, "meta": meta or {}}

    def messages(self, cid: str, limit: int = 200) -> list[dict]:
        with self.conn() as c:
            rows = c.execute(
                "SELECT id,role,content,meta,created_at FROM messages"
                " WHERE conversation_id=? ORDER BY created_at ASC, rowid ASC LIMIT ?",
                (cid, limit)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["meta"] = json.loads(d["meta"])
            except json.JSONDecodeError:
                d["meta"] = {}
            out.append(d)
        return out

    # --------------------------------------------------------------- projects
    def create_project(self, user_id: str, name: str, kind: str = "") -> dict:
        pid = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")[:40] or "project"
        with self.conn() as c:
            base, n = pid, 2
            while c.execute("SELECT 1 FROM projects WHERE id=?", (pid,)).fetchone():
                pid = f"{base}-{n}"; n += 1
            ts = now_iso()
            c.execute("INSERT INTO projects(id,user_id,name,kind,created_at,updated_at)"
                      " VALUES(?,?,?,?,?,?)", (pid, user_id, name[:120], kind[:40], ts, ts))
        return {"id": pid, "name": name, "kind": kind}

    def list_projects(self, user_id: str) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT id,name,kind,created_at,updated_at FROM projects"
                " WHERE user_id=? ORDER BY updated_at DESC", (user_id,)).fetchall()]

    def get_project(self, project_id: str, user_id: str) -> dict | None:
        with self.conn() as c:
            row = c.execute("SELECT * FROM projects WHERE id=? AND user_id=?",
                            (project_id, user_id)).fetchone()
        return dict(row) if row else None

    def touch_project(self, project_id: str, user_id: str, kind: str | None = None) -> None:
        with self.conn() as c:
            if kind is not None:
                c.execute("UPDATE projects SET updated_at=?, kind=? WHERE id=? AND user_id=?",
                          (now_iso(), kind, project_id, user_id))
            else:
                c.execute("UPDATE projects SET updated_at=? WHERE id=? AND user_id=?",
                          (now_iso(), project_id, user_id))

    def delete_project(self, project_id: str, user_id: str) -> bool:
        with self.conn() as c:
            cur = c.execute("DELETE FROM projects WHERE id=? AND user_id=?", (project_id, user_id))
            return cur.rowcount > 0

    # ---------------------------------------------------------------- memory
    def add_memory(self, user_id: str, content: str, kind: str = "fact",
                   project_id: str | None = None, source: str = "user",
                   pinned: bool = False) -> dict:
        if looks_secret(content):
            raise ValueError("refused to store what looks like a credential or secret")
        from .embed import embed_text
        mid = new_id("mem_")
        ts = now_iso()
        with self.conn() as c:
            c.execute("INSERT INTO memories(id,user_id,project_id,kind,content,embedding,"
                      "source,created_at,updated_at,pinned) VALUES(?,?,?,?,?,?,?,?,?,?)",
                      (mid, user_id, project_id, kind, content.strip()[:4000],
                       json.dumps(embed_text(content)), source, ts, ts, int(pinned)))
        return {"id": mid, "kind": kind, "content": content, "project_id": project_id}

    def list_memories(self, user_id: str, project_id: str | None = None) -> list[dict]:
        q = "SELECT id,kind,content,project_id,source,created_at,pinned FROM memories WHERE user_id=?"
        args: list[Any] = [user_id]
        if project_id:
            q += " AND (project_id=? OR project_id IS NULL)"
            args.append(project_id)
        q += " ORDER BY pinned DESC, created_at DESC"
        with self.conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    def update_memory(self, memory_id: str, user_id: str, content: str | None = None,
                      pinned: bool | None = None) -> None:
        from .embed import embed_text
        sets, args = [], []
        if content is not None:
            if looks_secret(content):
                raise ValueError("refused to store what looks like a credential")
            sets += ["content=?", "embedding=?"]
            args += [content.strip()[:4000], json.dumps(embed_text(content))]
        if pinned is not None:
            sets.append("pinned=?"); args.append(int(pinned))
        if not sets:
            return
        sets.append("updated_at=?"); args.append(now_iso())
        args += [memory_id, user_id]
        with self.conn() as c:
            c.execute(f"UPDATE memories SET {', '.join(sets)} WHERE id=? AND user_id=?", args)

    def delete_memory(self, memory_id: str, user_id: str) -> bool:
        with self.conn() as c:
            cur = c.execute("DELETE FROM memories WHERE id=? AND user_id=?", (memory_id, user_id))
            return cur.rowcount > 0

    def delete_all_memories(self, user_id: str) -> int:
        with self.conn() as c:
            cur = c.execute("DELETE FROM memories WHERE user_id=?", (user_id,))
            return cur.rowcount

    def search_memories(self, user_id: str, query: str, project_id: str | None = None,
                        top_k: int = 6, min_score: float = 0.08) -> list[dict]:
        from .embed import cosine, embed_text
        q = embed_text(query)
        rows = self.list_memories(user_id, project_id)
        with self.conn() as c:
            scored = []
            for r in rows:
                row = c.execute("SELECT embedding FROM memories WHERE id=?", (r["id"],)).fetchone()
                if not row:
                    continue
                try:
                    emb = json.loads(row["embedding"])
                except json.JSONDecodeError:
                    continue
                s = cosine(q, emb)
                if r["pinned"]:
                    s += 0.25
                if s >= min_score:
                    scored.append({**r, "score": round(s, 4)})
        scored.sort(key=lambda d: d["score"], reverse=True)
        return scored[:top_k]

    # ------------------------------------------------------------------ prefs
    def set_pref(self, user_id: str, key: str, value: str) -> None:
        if looks_secret(value):
            raise ValueError("refused to store what looks like a credential")
        with self.conn() as c:
            c.execute("INSERT INTO prefs(user_id,key,value) VALUES(?,?,?)"
                      " ON CONFLICT(user_id,key) DO UPDATE SET value=excluded.value",
                      (user_id, key[:80], value[:2000]))

    def get_prefs(self, user_id: str) -> dict[str, str]:
        with self.conn() as c:
            return {r["key"]: r["value"] for r in
                    c.execute("SELECT key,value FROM prefs WHERE user_id=?", (user_id,)).fetchall()}

    # ------------------------------------------------------------------ plans
    def save_plan(self, spec: dict, user_id: str, state: str = "running",
                  conversation_id: str | None = None, project_id: str | None = None) -> str:
        pid = spec.get("id") or new_id("plan_")
        ts = now_iso()
        with self.conn() as c:
            c.execute("INSERT INTO plans(id,conversation_id,project_id,user_id,goal,state,spec,"
                      "created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)"
                      " ON CONFLICT(id) DO UPDATE SET state=excluded.state,"
                      " spec=excluded.spec, updated_at=excluded.updated_at",
                      (pid, conversation_id, project_id, user_id, spec.get("goal", "")[:500],
                       state, json.dumps(spec), ts, ts))
        return pid

    def get_plan(self, plan_id: str, user_id: str) -> dict | None:
        with self.conn() as c:
            row = c.execute("SELECT * FROM plans WHERE id=? AND user_id=?",
                            (plan_id, user_id)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["spec"] = json.loads(d["spec"])
        return d

    def list_plans(self, user_id: str, limit: int = 25) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT id,goal,state,created_at,updated_at,project_id FROM plans"
                " WHERE user_id=? ORDER BY updated_at DESC LIMIT ?", (user_id, limit)).fetchall()]

    # -------------------------------------------------------------- benchmarks
    def add_benchmark(self, model_id: str, suite: str, score: float, total: float,
                      detail: dict) -> str:
        bid = new_id("bmk_")
        with self.conn() as c:
            c.execute("INSERT INTO benchmarks(id,model_id,suite,score,total,detail,created_at)"
                      " VALUES(?,?,?,?,?,?,?)",
                      (bid, model_id, suite, score, total, json.dumps(detail), now_iso()))
        return bid

    # --------------------------------------------------------- attached models
    def add_attached_model(self, base_url: str, model_name: str, api_key: str = "",
                           label: str = "", context: int = 32768,
                           created_by: str | None = None) -> dict:
        mid = "attached-" + short_hash(base_url + model_name, 8)
        with self.conn() as c:
            c.execute("INSERT OR REPLACE INTO attached_models"
                      "(id,kind,base_url,model_name,api_key,label,context,created_at,created_by)"
                      " VALUES(?,?,?,?,?,?,?,?,?)",
                      (mid, "hosted", base_url, model_name, api_key, label, context,
                       now_iso(), created_by))
        return {"id": mid, "base_url": base_url, "model_name": model_name,
                "label": label, "context": context}

    def list_attached_models(self, include_secret: bool = False) -> list[dict]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM attached_models ORDER BY created_at").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            if not include_secret:
                d.pop("api_key", None)
            out.append(d)
        return out

    def delete_attached_model(self, model_id: str) -> bool:
        with self.conn() as c:
            cur = c.execute("DELETE FROM attached_models WHERE id=?", (model_id,))
        return cur.rowcount > 0

    # ----------------------------------------------------- model verification
    def add_verification(self, model_id: str, fingerprint: str, verdict: str,
                         score: float, passed: bool, detail: dict) -> str:
        vid = new_id("ver_")
        with self.conn() as c:
            c.execute("INSERT INTO model_verifications"
                      "(id,model_id,fingerprint,verdict,score,passed,detail,created_at)"
                      " VALUES(?,?,?,?,?,?,?,?)",
                      (vid, model_id, fingerprint, verdict, float(score),
                       1 if passed else 0, json.dumps(detail), now_iso()))
        return vid

    def latest_verification(self, model_id: str) -> dict | None:
        with self.conn() as c:
            row = c.execute("SELECT * FROM model_verifications WHERE model_id=?"
                            " ORDER BY created_at DESC LIMIT 1", (model_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["detail"] = json.loads(d["detail"])
        except json.JSONDecodeError:
            d["detail"] = {}
        return d

    def list_verifications(self, limit: int = 20) -> list[dict]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM model_verifications"
                             " ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["detail"] = json.loads(d["detail"])
            except json.JSONDecodeError:
                d["detail"] = {}
            out.append(d)
        return out

    def list_benchmarks(self, limit: int = 40) -> list[dict]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM benchmarks ORDER BY created_at DESC LIMIT ?",
                             (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["detail"] = json.loads(d["detail"])
            except json.JSONDecodeError:
                d["detail"] = {}
            out.append(d)
        return out

    # ----------------------------------------------------------------- events
    def add_event(self, kind: str, payload: dict, user_id: str | None = None) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO events(id,user_id,kind,payload,created_at) VALUES(?,?,?,?,?)",
                      (new_id("evt_"), user_id, kind, json.dumps(payload, default=str), now_iso()))


store = MemoryStore()
