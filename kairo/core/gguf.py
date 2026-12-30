"""In-process GGUF provider (llama-cpp-python).

Facts about a weights file — architecture, parameter count, context window, quant,
licence — are read from the GGUF container by `gguf_meta`, never inferred from the
filename. The model is loaded lazily so that a large file does not slow application
startup or fail the whole registry if it is corrupt.

Capability is not asserted here. A loaded file is `unverified` until
`lab/verify.py` measures it and the registry records the verdict.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Iterator, Sequence

from .base import (GenerationConfig, Message, ModelInfo, Provider, ProviderError,
                   TIER_UNVERIFIED)
from .gguf_meta import GGUFError, estimate_resident_bytes, read_gguf_metadata
from ..config import settings
from ..util import get_logger

log = get_logger("kairo.core.gguf")


def free_ram_mb() -> int:
    """Available RAM in MiB, from /proc/meminfo (0 when unavailable)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def llama_cpp_available() -> tuple[bool, str]:
    """Is the inference runtime importable? Reported to the UI either way."""
    try:
        import llama_cpp  # noqa: F401
    except Exception as e:                      # ImportError or a broken native lib
        return False, f"llama-cpp-python unavailable ({e.__class__.__name__}: {e})"
    return True, "llama-cpp-python importable"


class GGUFProvider(Provider):
    def __init__(self, path: Path, info: ModelInfo, n_ctx: int = 0,
                 n_threads: int | None = None, auto_load: bool = False):
        self.path = Path(path)
        self.info = info
        self.meta = None
        self.blocked_reason = ""
        self.n_threads = n_threads or max(1, min(4, (os.cpu_count() or 2)))
        self._llm = None
        self._lock = threading.Lock()
        self._budget: dict = {}
        self._read_metadata()
        self.n_ctx = n_ctx or (self.meta.context_length if self.meta else 4096) or 4096
        # Keep the KV cache modest on small hosts: never exceed the file's own window.
        self.n_ctx = min(self.n_ctx, 8192)
        if auto_load:
            self.ensure_loaded()

    # ----------------------------------------------------------------- metadata
    def _read_metadata(self) -> None:
        try:
            self.meta = read_gguf_metadata(self.path)
        except GGUFError as e:
            self.blocked_reason = f"unreadable GGUF: {e}"
            self.info.available = False
            self.info.notes = self.blocked_reason
            log.error("gguf metadata failed for %s: %s", self.path, e)
            return
        m = self.meta
        self.info.architecture = m.architecture
        self.info.params = f"{m.parameter_count:,} ({m.params_human})"
        self.info.context = m.context_length or 4096
        self.info.license = m.license or m.license_name or "not declared in file"
        self.info.quant = m.quant
        self.info.file_bytes = m.file_bytes
        if m.name and self.info.label in ("", self.path.stem):
            self.info.label = m.name
        self._budget = estimate_resident_bytes(m, self.n_ctx_hint())
        self.info.notes = (f"{m.architecture} · {m.params_human} params · {m.quant} · "
                           f"ctx {m.context_length or 'unknown'} · "
                           f"est. RAM {self._budget['estimate_gb']} GB")

    def n_ctx_hint(self) -> int:
        return min((self.meta.context_length if self.meta else 4096) or 4096, 8192)

    def admission(self) -> tuple[bool, str]:
        """Refuse to load weights that cannot coexist with KAIRO and previews."""
        need_mb = int(self._budget.get("estimate_gb", 0) * 1024)
        free_mb = free_ram_mb()
        if need_mb and free_mb and need_mb > int(free_mb * 0.85):
            return False, (f"needs about {need_mb} MiB ({self._budget['formula']}) but only "
                           f"{free_mb} MiB is available — refusing rather than being "
                           f"OOM-killed. Free memory or choose a smaller quant.")
        return True, (f"fits: needs about {need_mb} MiB of {free_mb} MiB available")

    # -------------------------------------------------------------------- load
    def ensure_loaded(self) -> bool:
        if self._llm is not None:
            return True
        if self.blocked_reason:
            return False
        with self._lock:
            if self._llm is not None:
                return True
            ok, detail = llama_cpp_available()
            if not ok:
                self.blocked_reason = detail
                self.info.notes = detail
                return False
            fits, why = self.admission()
            if not fits:
                self.blocked_reason = why
                self.info.notes = why
                log.warning("refusing to load %s: %s", self.path.name, why)
                return False
            try:
                from llama_cpp import Llama
                self._llm = Llama(model_path=str(self.path), n_ctx=self.n_ctx,
                                  n_threads=self.n_threads, n_batch=128,
                                  verbose=False)
                self.info.available = True
                self.info.weight_path = str(self.path)
                self.info.notes = (f"loaded · {self.info.params} · {self.info.quant} · "
                                   f"ctx {self.n_ctx} · {self.n_threads} threads")
                log.info("loaded GGUF %s (%s, ctx %s)", self.path.name,
                         self.info.params, self.n_ctx)
                return True
            except Exception as e:              # native load failures are opaque
                self.blocked_reason = f"failed to load: {e}"[:400]
                self.info.notes = self.blocked_reason
                log.error("gguf load failed for %s: %s", self.path, e)
                return False

    # ------------------------------------------------------------- generation
    def _messages(self, messages: Sequence[Message]) -> list[dict]:
        return [{"role": m.get("role", "user"), "content": str(m.get("content", ""))}
                for m in messages]

    def _require(self):
        if not self.ensure_loaded():
            raise ProviderError(self.blocked_reason or "GGUF model unavailable")
        return self._llm

    def complete(self, messages: Sequence[Message], cfg: GenerationConfig) -> str:
        llm = self._require()
        with self._lock:
            out = llm.create_chat_completion(
                messages=self._messages(messages), max_tokens=cfg.max_tokens,
                temperature=cfg.temperature, top_p=cfg.top_p,
                stop=list(cfg.stop) or None)
        return (out["choices"][0]["message"]["content"] or "").strip()

    def stream(self, messages: Sequence[Message], cfg: GenerationConfig) -> Iterator[str]:
        llm = self._require()
        with self._lock:
            for chunk in llm.create_chat_completion(
                    messages=self._messages(messages), max_tokens=cfg.max_tokens,
                    temperature=cfg.temperature, top_p=cfg.top_p,
                    stop=list(cfg.stop) or None, stream=True):
                delta = chunk["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta

    def count_tokens(self, text: str) -> int:
        if self._llm is not None:
            try:
                return len(self._llm.tokenize(text.encode(), add_bos=False))
            except Exception:
                pass
        return max(1, len(text) // 4)

    # ----------------------------------------------------------------- health
    def health(self) -> tuple[bool, str]:
        if not self.ensure_loaded():
            return False, self.blocked_reason or "not loaded"
        # Loaded is not the same as working: prove it generates.
        try:
            out = self.complete([{"role": "user", "content": "Reply with: OK"}],
                                GenerationConfig(max_tokens=4, temperature=0.0))
        except Exception as e:
            return False, f"loaded but generation failed: {e}"
        if not out.strip():
            return False, "loaded but produced no tokens"
        return True, (f"generating · {self.info.params} · {self.info.quant} · "
                      f"ctx {self.n_ctx}")


def discover_gguf_models() -> list[tuple[Path, ModelInfo]]:
    """Scan models/ for GGUF files and describe each from its own metadata."""
    found: list[tuple[Path, ModelInfo]] = []
    scan_roots = [settings.paths.models, settings.paths.root / "uploads"]
    seen: set[Path] = set()
    for root in scan_roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.gguf")):
            if p in seen or not p.is_file():
                continue
            seen.add(p)
            model_id = ("gguf-" + p.stem.lower().replace(" ", "-")
                        .replace(".", "-").replace("_", "-"))[:60]
            info = ModelInfo(
                id=model_id,
                label=p.stem,
                provider="llama-cpp",
                params="reading GGUF metadata…",
                context=4096,
                tier=TIER_UNVERIFIED,
                license="read from GGUF metadata",
                origin="locally supplied GGUF — KAIRO did not train these weights",
                available=False,
                supports_tools=False,
                weight_path=str(p),
                notes="Capability is unverified until the probe battery is run.",
            )
            found.append((p, info))
    return found


def runtime_report() -> dict:
    """What the environment can actually do, for the model panel."""
    ok, detail = llama_cpp_available()
    ggufs = [p for root in (settings.paths.models, settings.paths.root / "uploads")
             if root.exists() for p in root.rglob("*.gguf")]
    return {
        "llama_cpp": ok,
        "llama_cpp_detail": detail,
        "gguf_files_found": len(ggufs),
        "free_ram_mb": free_ram_mb(),
        "threads": max(1, min(4, (os.cpu_count() or 2))),
    }
