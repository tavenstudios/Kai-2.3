"""Tests for the GGUF container reader, model loading policy and capability reporting.

The GGUF files here are written by `_write_gguf` directly from the container spec, so
the parser is checked against the format rather than against its own output. Real
third-party weights cannot be downloaded inside this sandbox (every weight host is
blocked); when one is placed in models/ the same code path is exercised for real.
"""
from __future__ import annotations

import json
import struct

import pytest

from kairo.core.gguf_meta import (GGUFError, estimate_resident_bytes,
                                  read_gguf_metadata)

# gguf value type ids used below
U32, STRING, ARRAY = 4, 8, 9
T_F32, T_F16 = 0, 1


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, vtype: int, value: bytes) -> bytes:
    return _s(key) + struct.pack("<I", vtype) + value


def _write_gguf(path, kv_entries, tensors, version: int = 3):
    """Write a spec-shaped GGUF header + metadata + tensor directory (no data)."""
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", version)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", len(kv_entries))
    for key, vtype, value in kv_entries:
        out += _kv(key, vtype, value)
    offset = 0
    for name, dims, type_id in tensors:
        out += _s(name)
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<I", type_id)
        out += struct.pack("<Q", offset)
        offset += 4096
    path.write_bytes(bytes(out))
    return path


@pytest.fixture()
def tiny_gguf(tmp_path):
    kv = [
        ("general.architecture", STRING, _s("llama")),
        ("general.name", STRING, _s("Test Model 1.7B")),
        ("general.license", STRING, _s("apache-2.0")),
        ("general.license.link", STRING, _s("https://example.invalid/licence")),
        ("llama.context_length", U32, struct.pack("<I", 4096)),
        ("llama.embedding_length", U32, struct.pack("<I", 32)),
        ("general.alignment", U32, struct.pack("<I", 32)),
        # array of strings, the shape tokenizer vocabularies take
        ("tokenizer.ggml.tokens", ARRAY,
         struct.pack("<I", STRING) + struct.pack("<Q", 3) + _s("a") + _s("b") + _s("c")),
    ]
    tensors = [
        ("token_embd.weight", (64, 32), T_F16),      # 2048 elements
        ("blk.0.attn_q.weight", (32, 32), T_F32),    # 1024 elements
    ]
    return _write_gguf(tmp_path / "test-model.gguf", kv, tensors)


def test_metadata_is_read_from_the_file(tiny_gguf):
    info = read_gguf_metadata(tiny_gguf)
    assert info.architecture == "llama"
    assert info.name == "Test Model 1.7B"
    assert info.context_length == 4096
    assert info.version == 3
    assert info.tensor_count == 2
    # parameter count is computed from the tensor directory, not declared by anyone
    assert info.parameter_count == 2048 + 1024
    assert info.params_human == "3.1K"
    assert info.license == "apache-2.0"
    assert info.license_link == "https://example.invalid/licence"
    assert info.file_bytes > 0


def test_metadata_public_payload_is_serialisable(tiny_gguf):
    body = read_gguf_metadata(tiny_gguf).public()
    assert json.loads(json.dumps(body))["architecture"] == "llama"
    assert body["quant"] in {"F16", "F32"}   # dominant tensor type, whatever it is
    assert "license" in body


def test_arrays_parse_without_exploding(tiny_gguf):
    info = read_gguf_metadata(tiny_gguf)
    assert info.kv["tokenizer.ggml.tokens"] == ["a", "b", "c"]


def test_rejects_non_gguf_and_truncated_files(tmp_path):
    bogus = tmp_path / "bogus.gguf"
    bogus.write_bytes(b"NOTGGUF" + b"\x00" * 64)
    with pytest.raises(GGUFError):
        read_gguf_metadata(bogus)

    truncated = tmp_path / "truncated.gguf"
    truncated.write_bytes(b"GGUF" + struct.pack("<I", 3))  # header cut short
    with pytest.raises(GGUFError):
        read_gguf_metadata(truncated)

    tiny = tmp_path / "tiny.gguf"
    tiny.write_bytes(b"GG")
    with pytest.raises(GGUFError):
        read_gguf_metadata(tiny)


def test_unknown_version_is_refused(tmp_path):
    p = _write_gguf(tmp_path / "v9.gguf", [], [], version=9)
    with pytest.raises(GGUFError) as err:
        read_gguf_metadata(p)
    assert "unsupported GGUF version" in str(err.value)


def test_resident_estimate_shows_its_arithmetic(tiny_gguf):
    info = read_gguf_metadata(tiny_gguf)
    est = estimate_resident_bytes(info, context=4096)
    assert est["weights_bytes"] == info.file_bytes
    assert est["estimate_bytes"] > est["weights_bytes"]
    assert "weights" in est["formula"]
    assert est["estimate_gb"] >= 0.29      # overhead alone is 300 MiB


# ------------------------------------------------- provider behaviour with a real file
def test_provider_reports_an_unloadable_file_honestly(tiny_gguf):
    """A metadata-valid file with no tensor data must fail with a reason, not a crash."""
    from kairo.core.base import ModelInfo
    from kairo.core import gguf as gguf_mod

    from kairo.core.base import TIER_UNVERIFIED
    info = ModelInfo(id="tiny", label="tiny", provider="llama-cpp", params="?",
                     context=2048, tier=TIER_UNVERIFIED)
    prov = gguf_mod.GGUFProvider(tiny_gguf, info)
    # metadata is still reported, because it is read from the container
    assert prov.meta is not None and prov.meta.parameter_count == 3072
    assert info.tier == TIER_UNVERIFIED

    ok_runtime, _ = gguf_mod.llama_cpp_available()
    if not ok_runtime:
        pytest.skip("llama-cpp-python not installed in this environment")

    assert prov.ensure_loaded() is False
    assert "failed to load" in prov.blocked_reason.lower()
    with pytest.raises(Exception):
        prov.complete([{"role": "user", "content": "hi"}],
                      __import__("kairo.core.base", fromlist=["GenerationConfig"])
                      .GenerationConfig(max_tokens=2))
    ok, detail = prov.health()
    assert ok is False and detail


def test_discovery_labels_new_files_unverified_not_capable(tmp_path, monkeypatch):
    """Discovery must never confer capability: a file on disk is unproven until probed."""
    from kairo.core import gguf as gguf_mod
    from kairo.config import settings

    p = _write_gguf(tmp_path / "models" / "candidate.gguf"
                    if (tmp_path / "models").mkdir() or True else tmp_path / "x.gguf",
                    [("general.architecture", STRING, _s("qwen3"))],
                    [("blk.0.attn_q.weight", (8, 8), T_F32)])
    monkeypatch.setattr(settings.paths, "models", tmp_path / "models", raising=False)
    found = gguf_mod.discover_gguf_models()
    assert found, "the file should be discovered"
    _, info = found[0]
    assert info.tier == "unverified"
    assert info.supports_tools is False
