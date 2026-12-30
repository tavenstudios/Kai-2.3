"""Intelligence-layer tests: hosted adapter, capability battery, tier policy.

The hosted adapter is exercised against a real HTTP server on localhost (two of them:
one that follows instructions and one that does not), because an adapter that has
never spoken to a socket is not implemented — it is a hypothesis.

No third-party weights exist in this environment (every weight host is blocked), so
GGUF behaviour is covered by the container parser and by admission arithmetic. When a
real file appears in models/, the same provider path runs for real.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kairo.core.base import TIER_CAPABLE, TIER_UNVERIFIED, ProviderError
from kairo.core.gguf_meta import GGUFInfo, estimate_resident_bytes


# --------------------------------------------------------------------- fixtures
def _answer_good(prompt: str) -> str:
    p = prompt.lower()
    if "ready" in p:
        return "READY"
    if '"status":"ok"' in p:
        return '{"status":"ok","count":3}'
    if "four word sentence about the sea" in p:
        return "Waves roll past rocks"
    if "17 * 23" in p:
        return "391"
    if "zorblax" in p:
        return "UNKNOWN"
    if "run my unit tests" in p:
        return "test_run"
    return "OK"


def _answer_bad(prompt: str) -> str:
    return "Sure! Here is a long, chatty paragraph that ignores every constraint."


def _make_handler(answer, models=None, fail_with: int | None = None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):        # keep test output clean
            pass

        def _json(self, code: int, payload: dict):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                if fail_with:
                    return self._json(fail_with, {"error": "boom"})
                return self._json(200, {"data": [{"id": m} for m in (models or ["mock"])]})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("content-length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            if fail_with:
                return self._json(fail_with, {"error": "boom"})
            try:
                body = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                return self._json(400, {"error": "bad json"})
            messages = body.get("messages") or []
            prompt = "\n".join(str(m.get("content", "")) for m in messages)
            text = answer(prompt)

            if body.get("stream"):
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for piece in (text[: len(text) // 2], text[len(text) // 2:]):
                    frame = {"choices": [{"delta": {"content": piece}}]}
                    self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self._json(200, {"choices": [{"message": {"content": text}}]})

    return Handler


class _Server:
    def __init__(self, handler):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def good_server():
    srv = _Server(_make_handler(_answer_good, ["mock-good"]))
    yield srv
    srv.close()


@pytest.fixture()
def bad_server():
    srv = _Server(_make_handler(_answer_bad, ["mock-bad"]))
    yield srv
    srv.close()


@pytest.fixture()
def dead_url():
    """A port that is closed: nothing is listening there."""
    srv = _Server(_make_handler(_answer_good))
    url = srv.url
    srv.close()
    return url


# ----------------------------------------------------------- hosted adapter core
def test_hosted_adapter_streams_and_completes(good_server):
    from kairo.core.base import GenerationConfig, ModelInfo
    from kairo.core.openai_compat import OpenAICompatProvider

    info = ModelInfo(id="mock-good", label="mock", provider="openai-compatible",
                     params="?", context=8192, tier=TIER_UNVERIFIED)
    p = OpenAICompatProvider(info, good_server.url, "", "mock-good")

    out = p.complete([{"role": "user", "content": "Reply with exactly READY"}],
                     GenerationConfig(max_tokens=8, temperature=0.0))
    assert out.strip() == "READY"

    chunks = list(p.stream([{"role": "user", "content": "say hi"}],
                           GenerationConfig(max_tokens=8)))
    assert "".join(chunks).strip()

    ok, detail = p.health()
    assert ok and "advertised models" in detail
    assert info.available is True


def test_hosted_adapter_reports_unreachable_truthfully(dead_url):
    from kairo.core.base import GenerationConfig, ModelInfo
    from kairo.core.openai_compat import OpenAICompatProvider

    info = ModelInfo(id="dead", label="dead", provider="openai-compatible",
                     params="?", context=8192)
    p = OpenAICompatProvider(info, dead_url, "", "dead")
    ok, detail = p.health()
    assert ok is False
    assert "unreachable" in detail.lower() or "refused" in detail.lower()
    with pytest.raises(ProviderError):
        p.complete([{"role": "user", "content": "hi"}], GenerationConfig(max_tokens=4))


def test_hosted_adapter_retries_then_raises_on_500():
    srv = _Server(_make_handler(_answer_good, fail_with=500))
    try:
        from kairo.core.base import GenerationConfig, ModelInfo
        from kairo.core.openai_compat import OpenAICompatProvider
        info = ModelInfo(id="err", label="err", provider="openai-compatible",
                         params="?", context=1024)
        p = OpenAICompatProvider(info, srv.url, "", "err", retries=1)
        ok, detail = p.health()
        assert ok is False
        with pytest.raises(ProviderError) as err:
            p.complete([{"role": "user", "content": "hi"}],
                       GenerationConfig(max_tokens=4))
        assert "500" in str(err.value)
    finally:
        srv.close()


# ------------------------------------------------------------- capability battery
def test_battery_passes_an_instruction_follower(good_server):
    from kairo.lab.verify import verify_provider
    from kairo.core.base import ModelInfo
    from kairo.core.openai_compat import OpenAICompatProvider

    info = ModelInfo(id="mock-good", label="mock-good", provider="openai-compatible",
                     params="?", context=8192, tier=TIER_UNVERIFIED)
    report = verify_provider(OpenAICompatProvider(info, good_server.url, "", "mock-good"))
    assert report["verdict"] == TIER_CAPABLE, report["probes"]
    assert report["passed"] == report["total"]
    assert report["critical_failures"] == []
    assert report["throughput_tokens_per_second"] >= 0
    # every probe keeps its raw output so a human can audit the grade
    assert all("output" in p and "why" in p for p in report["probes"])


def test_battery_refuses_to_call_a_chatty_model_capable(bad_server):
    from kairo.lab.verify import verify_provider
    from kairo.core.base import ModelInfo
    from kairo.core.openai_compat import OpenAICompatProvider

    info = ModelInfo(id="mock-bad", label="mock-bad", provider="openai-compatible",
                     params="?", context=8192, tier=TIER_UNVERIFIED)
    report = verify_provider(OpenAICompatProvider(info, bad_server.url, "", "mock-bad"))
    assert report["verdict"] == TIER_UNVERIFIED
    assert report["critical_failures"], "a chatty model must fail the critical probes"


def test_battery_marks_the_demo_checkpoint_as_demo(good_server):
    """Even a 'perfect' score cannot turn the in-repo checkpoint into a chat model."""
    from kairo.lab.verify import verify_provider
    from kairo.core.base import ModelInfo
    from kairo.core.openai_compat import OpenAICompatProvider

    info = ModelInfo(id="mock-good", label="mock", provider="openai-compatible",
                     params="?", context=8192, tier="demo")
    assert verify_provider(OpenAICompatProvider(info, good_server.url, "", "mock-good"))[
        "verdict"] == "demo"


# ---------------------------------------------------------- registry tier policy
def test_attach_verify_and_earn_the_capable_tier(good_server):
    from kairo.core.registry import registry

    mid = None
    try:
        out = registry.attach_hosted(good_server.url, "mock-good", label="Mock good")
        mid = out["attached"]["id"]
        attached = next(m for m in out["models"] if m["id"] == mid)
        assert attached["tier"] == TIER_UNVERIFIED, "attaching must not confer capability"

        report = registry.verify(mid)
        assert report["verdict"] == TIER_CAPABLE
        active = next(m for m in registry.list() if m["id"] == mid)
        assert active["tier"] == TIER_CAPABLE
        assert active["verify_score"] > 0
        assert active["verified_at"]
    finally:
        if mid:
            registry.forget(mid)


def test_stale_verification_does_not_survive_a_changed_fingerprint(bad_server):
    from kairo.core.registry import registry
    from kairo.memory.store import store

    mid = None
    try:
        out = registry.attach_hosted(bad_server.url, "mock-bad", label="Mock bad")
        mid = out["attached"]["id"]
        # forge a passing verdict for a *different* build of this model id
        store.add_verification(model_id=mid, fingerprint="not-the-real-fingerprint",
                               verdict=TIER_CAPABLE, score=100.0, passed=True,
                               detail={"probes": []})
        registry.rebuild()
        model = next(m for m in registry.list() if m["id"] == mid)
        assert model["tier"] == TIER_UNVERIFIED
        assert "re-run" in model["notes"].lower()
    finally:
        if mid:
            registry.forget(mid)


def test_forget_removes_attached_models_but_never_the_checkpoint():
    from kairo.core.registry import registry
    out = registry.attach_hosted("http://127.0.0.1:9", "ghost", label="Ghost")
    mid = out["attached"]["id"]
    assert registry.forget(mid)["removed"]
    assert all(m["id"] != mid for m in registry.list())
    with pytest.raises(ProviderError):
        registry.forget("kairo-nano-1")


def test_attach_validates_the_url():
    from kairo.core.registry import registry
    with pytest.raises(ProviderError):
        registry.attach_hosted("ftp://example.invalid", "x")


# ------------------------------------------------------------ admission control
def test_admission_refuses_weights_that_cannot_fit():
    """A 3 B model on this host must be refused with arithmetic, not OOM-killed."""
    from kairo.core.gguf import GGUFProvider
    from kairo.core.base import ModelInfo
    from pathlib import Path

    info = ModelInfo(id="big", label="big", provider="llama-cpp", params="?", context=4096)
    prov = GGUFProvider.__new__(GGUFProvider)          # no file needed for the check
    prov.path = Path("/tmp/imaginary.gguf")
    prov.info = info
    prov.n_threads = 2
    prov._llm = None
    prov._lock = threading.Lock()
    prov.blocked_reason = ""
    prov.meta = None
    fake = GGUFInfo(path=str(prov.path), version=3, context_length=8192,
                    file_bytes=int(3.5 * 1024 ** 3), parameter_count=3_000_000_000)
    prov._budget = estimate_resident_bytes(fake, 8192)
    prov.n_ctx = 8192

    fits, why = prov.admission()
    assert fits is False
    assert "available" in why and "MiB" in why
    assert "refusing" in why


def test_resident_estimate_grows_with_context():
    small = GGUFInfo(path="x", version=3, file_bytes=1024 ** 3, context_length=2048)
    assert (estimate_resident_bytes(small, 16384)["estimate_bytes"]
            > estimate_resident_bytes(small, 2048)["estimate_bytes"])


def test_model_endpoints_expose_runtime_and_verification(api_client):
    api_client.post("/api/auth/login", json={"api_key": "kairo_test_key_" + "x" * 24})
    body = api_client.get("/api/models").json()
    assert "models" in body and "active" in body
    assert "runtime" in body
    assert "llama_cpp" in body["runtime"]
    assert isinstance(body["verifications"], list)
    assert api_client.get("/api/models/nonexistent/verification").json()["verified"] is False
