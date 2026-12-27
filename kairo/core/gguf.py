"""In-process GGUF provider (llama-cpp-python), for machines that hold real weights.

Not used in the restricted preview sandbox (no weight host is reachable and RAM is
3.8 GiB), but wired so dropping a GGUF into models/ activates it with no other
code changes. Recommended weights and measured hardware fit: docs/MODEL_SELECTION.md.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Iterator, Sequence

from .base import GenerationConfig, Message, ModelInfo, Provider, ProviderError, TIER_CAPABLE
from ..config import settings
from ..util import get_logger

log = get_logger("kairo.core.gguf")


class GGUFProvider(Provider):
    def __init__(self, path: Path, info: ModelInfo, n_ctx: int = 4096, n_threads: int = 2):
        self.path = Path(path)
        self.info = info
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self._llm = None
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        try:
            from llama_cpp import Llama  # optional dependency
        except ImportError:
            self.info.notes = ("llama-cpp-python not installed on this environment. "
                               "Install with: pip install llama-cpp-python")
            return
        if not self.path.exists():
            self.info.notes = f"weights missing at {self.path}"
            return
        try:
            self._llm = Llama(model_path=str(self.path), n_ctx=self.n_ctx,
                              n_threads=self.n_threads, verbose=False)
            self.info.available = True
            self.info.weight_path = str(self.path)
        except Exception as e:
            self.info.notes = f"failed to load GGUF: {e}"
            log.error("gguf load failed: %s", e)

    def _messages(self, messages: Sequence[Message]) -> list[dict]:
        return [{"role": m.get("role", "user"), "content": str(m.get("content", ""))} for m in messages]

    def complete(self, messages: Sequence[Message], cfg: GenerationConfig) -> str:
        if not self._llm:
            raise ProviderError(self.info.notes or "GGUF model unavailable")
        with self._lock:
            out = self._llm.create_chat_completion(
                messages=self._messages(messages), max_tokens=cfg.max_tokens,
                temperature=cfg.temperature, top_p=cfg.top_p,
                stop=list(cfg.stop) or None)
        return out["choices"][0]["message"]["content"] or ""

    def stream(self, messages: Sequence[Message], cfg: GenerationConfig) -> Iterator[str]:
        if not self._llm:
            raise ProviderError(self.info.notes or "GGUF model unavailable")
        with self._lock:
            for chunk in self._llm.create_chat_completion(
                    messages=self._messages(messages), max_tokens=cfg.max_tokens,
                    temperature=cfg.temperature, top_p=cfg.top_p,
                    stop=list(cfg.stop) or None, stream=True):
                delta = chunk["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta

    def health(self) -> tuple[bool, str]:
        if self._llm:
            return True, f"loaded {self.path.name}"
        return False, self.info.notes or "not loaded"


def discover_gguf_models() -> list[tuple[Path, ModelInfo]]:
    """Scan models/ for GGUF files and describe them without claiming capabilities."""
    found: list[tuple[Path, ModelInfo]] = []
    for p in sorted(settings.paths.models.rglob("*.gguf")):
        name = p.stem
        found.append((p, ModelInfo(
            id=name.lower().replace(" ", "-"),
            label=name,
            provider="llama-cpp",
            params="unknown (verify from GGUF metadata)",
            context=4096,
            tier=TIER_CAPABLE,
            license="inherited from the upstream model — see its licence file",
            origin="locally supplied GGUF; KAIRO did not train these weights",
            available=False,
            supports_tools=False,
            notes="Capabilities are unverified until lab/eval.py is run against this model.",
        )))
    return found
