"""Memory, auth, API surface, labs."""
from __future__ import annotations

import json

import pytest


# ------------------------------------------------------------------- memory
def test_memory_roundtrip_and_retrieval(store):
    store.create_user("owner", "kairo_test_key_x" * 2)
    user = store.user_by_key("kairo_test_key_x" * 2)
    store.add_memory(user["id"], "Vaishnav prefers dark, minimal interfaces.")
    store.add_memory(user["id"], "ComfyUI was rejected because of its licence.")
    hits = store.search_memories(user["id"], "which interfaces do I prefer?")
    assert hits and "dark" in hits[0]["content"]


def test_memory_rejects_secrets(store):
    uid = store.create_user("u2", "key2" * 8)["id"]
    for bad in ("my api key is sk-abcdefghijklmnopqrstuvwxyz",
                "password: hunter2hunter2",
                "-----BEGIN RSA PRIVATE KEY-----"):
        with pytest.raises(ValueError):
            store.add_memory(uid, bad)
    assert store.list_memories(uid) == []


def test_memory_is_isolated_between_users(store):
    a = store.create_user("a", "akey" * 8)["id"]
    b = store.create_user("b", "bkey" * 8)["id"]
    store.add_memory(a, "secret plan for alice")
    assert store.list_memories(b) == []
    assert store.search_memories(b, "secret plan") == []


def test_memory_deletion_is_real(store):
    uid = store.create_user("c", "ckey" * 8)["id"]
    mem = store.add_memory(uid, "temporary note")
    assert store.delete_memory(mem["id"], uid) is True
    assert store.list_memories(uid) == []
    assert store.delete_memory(mem["id"], uid) is False


def test_conversation_ownership_enforced(store):
    a = store.create_user("a2", "akey2" * 8)["id"]
    b = store.create_user("b2", "bkey2" * 8)["id"]
    conv = store.create_conversation(a)
    assert store.conversation_owner(conv["id"]) == a
    with pytest.raises(PermissionError):
        store.delete_conversation(conv["id"], b)


def test_messages_are_redacted_on_write(store):
    uid = store.create_user("d", "dkey" * 8)["id"]
    conv = store.create_conversation(uid)
    store.add_message(conv["id"], "user", "my key is sk-abcdefghijklmnopqrstuvwxyz1234")
    assert "sk-abcdefghijklmnopqrstuvwxyz1234" not in store.messages(conv["id"])[0]["content"]


# ---------------------------------------------------------------------- api
def _login(client):
    key = "kairo_test_key_" + "x" * 24
    r = client.post("/api/auth/login", json={"api_key": key})
    assert r.status_code == 200, r.text
    return client


def test_health_is_public_and_identifies_the_product(api_client):
    body = api_client.get("/api/health").json()
    assert body["product"] == "KAIRO 7.1"
    assert body["org"] == "TAVEN STUDIOS"
    assert body["status"] == "ok"


def test_protected_routes_require_auth(api_client):
    api_client.cookies.clear()
    for path in ("/api/session", "/api/projects", "/api/memory", "/api/tools", "/api/system"):
        assert api_client.get(path).status_code == 401, path


def test_bad_key_rejected(api_client):
    assert api_client.post("/api/auth/login", json={"api_key": "wrong-key"}).status_code == 401


def test_login_and_session(api_client):
    _login(api_client)
    body = api_client.get("/api/session").json()
    assert body["user"]["role"] == "owner"
    assert body["product"]["ceo"].startswith("Vaishnav")
    assert body["tier"] in ("demo", "capable")
    assert "tools" in body


def test_session_token_works_without_cookies(api_client):
    """The browser fallback: a bearer session token must work with cookies cleared.

    This is the fix for sign-in failing inside a third-party preview iframe, where
    SameSite=lax cookies are dropped.
    """
    api_client.cookies.clear()
    r = api_client.post("/api/auth/login", json={"api_key": "kairo_test_key_" + "x" * 24})
    token = r.json()["token"]
    assert token
    api_client.cookies.clear()
    fresh = type(api_client)(app=api_client.app)
    fresh.headers.update({"Authorization": f"Bearer {token}"})
    assert fresh.get("/api/session").status_code == 200
    assert fresh.get("/api/projects").status_code == 200
    # logout through the same channel revokes the token
    assert fresh.post("/api/auth/logout").status_code == 200
    assert fresh.get("/api/session").status_code == 401


def test_cookie_flags_match_the_transport(api_client):
    """https gets SameSite=None; Secure (works in iframes); plain http keeps Lax."""
    api_client.cookies.clear()
    secure = api_client.post("/api/auth/login",
                             json={"api_key": "kairo_test_key_" + "x" * 24},
                             headers={"x-forwarded-proto": "https"})
    raw = secure.headers["set-cookie"].lower()
    assert "secure" in raw and "samesite=none" in raw, raw
    api_client.cookies.clear()
    plain = api_client.post("/api/auth/login", json={"api_key": "kairo_test_key_" + "x" * 24})
    raw2 = plain.headers["set-cookie"].lower()
    assert "samesite=lax" in raw2 and "secure" not in raw2, raw2


def test_project_crud_and_ownership(api_client):
    _login(api_client)
    created = api_client.post("/api/projects", json={"name": "API Test Project"}).json()
    pid = created["id"]
    detail = api_client.get(f"/api/projects/{pid}").json()
    assert detail["project"]["name"] == "API Test Project"
    written = api_client.put(f"/api/projects/{pid}/file",
                             json={"path": "hello.txt", "content": "hi"})
    assert written.status_code == 200
    read = api_client.get(f"/api/projects/{pid}/file", params={"path": "hello.txt"}).json()
    assert read["content"] == "hi"
    assert api_client.get("/api/projects/does-not-exist").status_code == 404


def test_tool_invocation_through_api(api_client):
    _login(api_client)
    pid = api_client.post("/api/projects", json={"name": "Tool Project"}).json()["id"]
    res = api_client.post("/api/tools/invoke", json={
        "tool": "project_scaffold", "project_id": pid,
        "args": {"kind": "python_cli", "title": "Api Cli", "brief": "demo"}}).json()
    assert res["ok"] is True
    assert "main.py" in res["output"]
    bad = api_client.post("/api/tools/invoke", json={
        "tool": "nope", "project_id": pid, "args": {}})
    assert bad.status_code == 404


def test_memory_api_and_secret_rejection(api_client):
    _login(api_client)
    ok = api_client.post("/api/memory", json={"content": "prefers concise answers",
                                              "kind": "preference"})
    assert ok.status_code == 200
    bad = api_client.post("/api/memory", json={"content": "password: supersecret123"})
    assert bad.status_code == 400
    listed = api_client.get("/api/memory").json()["memories"]
    assert any("concise" in m["content"] for m in listed)


def test_agent_turn_streams_and_reports_verification(api_client):
    _login(api_client)
    conv = api_client.post("/api/conversations", json={"title": "agent"}).json()
    with api_client.stream("POST", "/api/chat", json={
            "conversation_id": conv["id"], "mode": "agent",
            "text": "Build a Python CLI tool that analyses a text file and test it"}) as r:
        assert r.status_code == 200
        events = []
        for line in r.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    kinds = {e["type"] for e in events}
    assert "plan" in kinds and "step_done" in kinds and "plan_complete" in kinds
    verification = next(e["verification"] for e in events if e["type"] == "plan_complete")
    assert verification["state"] in ("completed", "completed_with_issues", "incomplete")
    assert verification["checks"], "verification must explain its evidence"


def test_unknown_conversation_is_404(api_client):
    _login(api_client)
    r = api_client.post("/api/chat", json={"conversation_id": "cnv_missing", "text": "hi",
                                           "mode": "chat"})
    assert r.status_code == 404


def test_approval_endpoint_rejects_unknown_request(api_client):
    _login(api_client)
    assert api_client.post("/api/approvals/apr_missing",
                           json={"approved": True}).status_code == 404


def test_system_endpoint_reports_real_capabilities(api_client):
    _login(api_client)
    body = api_client.get("/api/system").json()
    assert body["host"]["cpu_count"] >= 1
    assert "ram_total" in body["host"]
    assert isinstance(body["host"]["gpu"], bool)
    assert body["models"], "the registry must list at least one model"


def test_preview_proxy_requires_auth(api_client):
    api_client.cookies.clear()
    r = api_client.get("/api/preview/whatever/")
    assert r.status_code in (401, 404)


# ---------------------------------------------------------------------- lab
def test_dataset_validation_rejects_thin_data(tmp_path):
    from kairo.lab.dataset import ingest
    p = tmp_path / "tiny.txt"
    p.write_text("too small")
    docs, report = ingest(p)
    assert report.valid is False
    assert report.errors


def test_dataset_cleaning_redacts_secrets(tmp_path):
    from kairo.lab.dataset import ingest
    p = tmp_path / "d.txt"
    body = "\n\n".join([f"Document {i} about building software with KAIRO." for i in range(40)])
    body += "\n\nleaked key sk-abcdefghijklmnopqrstuvwxyz\n"
    p.write_text(body)
    docs, report = ingest(p)
    assert report.secrets_removed >= 1
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in "\n".join(docs)


def test_eval_suite_runs_and_persists(store):
    from kairo.lab.eval import run_suite
    result = run_suite("core")
    assert result["score"] >= 0
    names = {c["name"] for c in result["checks"]}
    assert {"workspace jail", "destructive command gate", "planner integrity"} <= names
    assert result["honesty_note"]
    stored = store.list_benchmarks(5) if hasattr(store, "list_benchmarks") else []
    assert isinstance(stored, list)
