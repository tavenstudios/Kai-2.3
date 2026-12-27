"""Tokenizer, sandbox and filesystem-safety tests."""
from __future__ import annotations

import pytest

from kairo.core.tokenizer import ASSISTANT, BPETokenizer, EOS, USER
from kairo.runtime.sandbox import SandboxViolation

SAMPLES = [
    "KAIRO builds real software.",
    "def add(a, b):\n    return a + b\n",
    "unicode: ✓ é ü — 4 + 4 = 8",
    "emoji 🚀 and symbols @#$%^&*()",
]


@pytest.fixture(scope="module")
def tokenizer():
    corpus = ["hello world this is KAIRO"] * 50 + SAMPLES * 10
    return BPETokenizer.train(corpus, vocab_size=600)


@pytest.mark.parametrize("text", SAMPLES)
def test_roundtrip_is_lossless(tokenizer, text):
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_specials_are_atomic(tokenizer):
    ids = tokenizer.encode(f"{USER}hi{EOS}", allowed_special=[USER, EOS])
    assert tokenizer.specials[USER] in ids
    assert tokenizer.decode(ids, skip_special=False).startswith(USER)


def test_chat_template_ordering(tokenizer):
    rendered = tokenizer.apply_chat([{"role": "system", "content": "be brief"},
                                     {"role": "user", "content": "hi"}])
    assert rendered.startswith("<|bos|>")
    assert rendered.index("<|system|>") < rendered.index("<|user|>")
    assert rendered.endswith(ASSISTANT)


def test_save_load_roundtrip(tokenizer, tmp_path):
    p = tmp_path / "tok.json"
    tokenizer.save(p)
    loaded = BPETokenizer.load(p)
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.encode("round trip") == tokenizer.encode("round trip")
    assert loaded.stats()["corpus_hash"] == tokenizer.stats()["corpus_hash"]


# --------------------------------------------------------------------- sandbox
def test_path_traversal_is_blocked(workspace):
    with pytest.raises(PermissionError):
        workspace.path("../../etc/passwd")
    with pytest.raises(PermissionError):
        workspace.write("../escape.txt", "nope")


def test_write_read_edit_backup(workspace):
    info = workspace.write("src/app.py", "print('v1')\n")
    assert info["created"] is True
    workspace.write("src/app.py", "print('v2')\n")
    assert "v2" in workspace.read("src/app.py")
    edited = workspace.edit("src/app.py", "v2", "v3")
    assert edited["backup"], "an edit must leave a backup of the previous content"
    assert "v3" in workspace.read("src/app.py")


def test_edit_requires_unique_match(workspace):
    workspace.write("a.txt", "x x")
    with pytest.raises(ValueError):
        workspace.edit("a.txt", "x", "y")


def test_destructive_command_requires_approval(executor):
    with pytest.raises(SandboxViolation):
        executor.run("rm -rf build")


def test_blocked_command_fragments(executor):
    with pytest.raises(SandboxViolation):
        executor.run("rm -rf / --no-preserve-root")


def test_command_timeout_is_enforced(executor):
    result = executor.run("sleep 5", timeout=1)
    assert result.timed_out is True
    assert result.ok is False


def test_environment_is_sanitised(executor):
    import os
    os.environ["SUPER_SECRET_TOKEN"] = "should-not-leak"
    result = executor.run("echo TOKEN=${SUPER_SECRET_TOKEN:-absent}")
    assert "should-not-leak" not in result.stdout
    assert "absent" in result.stdout
    del os.environ["SUPER_SECRET_TOKEN"]


def test_python_execution_returns_real_output(executor):
    result = executor.run_python(code="import sys; print('hello from', sys.version_info[0])")
    assert result.ok
    assert "hello from 3" in result.stdout
    assert result.exit_code == 0


def test_python_failure_is_reported_not_hidden(executor):
    result = executor.run_python(code="raise ValueError('boom')")
    assert result.ok is False
    assert result.exit_code != 0
    assert "boom" in result.stderr
