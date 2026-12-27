"""In-process provider for KAIRO's own trained NumPy transformer (demo tier)."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Iterator, Sequence

from .base import GenerationConfig, Message, ModelInfo, Provider, ProviderError, TIER_DEMO
from .nano import NanoLM, NanoConfig
from .tokenizer import (ASSISTANT, BPETokenizer, EOS, USER, SYSTEM, TOOL)
from ..config import settings
from ..util import get_logger

log = get_logger("kairo.core.nano_provider")


class NanoProvider(Provider):
    """Loads models/nano-1/{model.npz,tokenizer.json}. Honest about its tier."""

    def __init__(self, model_id: str = "kairo-nano-1"):
        self.dir = settings.paths.models / "nano-1"
        self.model: NanoLM | None = None
        self.tok: BPETokenizer | None = None
        self._lock = threading.Lock()
        self.info = ModelInfo(
            id=model_id,
            label="KAIRO Nano-1 (pipeline verification model)",
            provider="kairo-nano",
            params="~1M",
            context=192,
            tier=TIER_DEMO,
            license="Apache-2.0 (trained in-repo from project-authored corpus)",
            origin="trained from scratch inside KAIRO Learning Lab; no third-party weights",
            available=False,
            notes="Small local transformer. Verifies the inference/training pipeline end to end. "
                  "It is not instruction-capable and KAIRO will not pretend that it is.",
        )
        self._load()

    def _load(self) -> None:
        mp, tp, cp = self.dir / "model.npz", self.dir / "tokenizer.json", self.dir / "config.json"
        if not (mp.exists() and tp.exists() and cp.exists()):
            self.info.notes += " No checkpoint found — run: python -m kairo.lab.train --preset nano-1"
            return
        try:
            import json
            cfg = NanoConfig.from_dict(json.loads(cp.read_text()))
            self.tok = BPETokenizer.load(tp)
            self.model = NanoLM.load(mp, cfg)
            self.info.available = True
            self.info.params = f"~{self.model.count_params() / 1e6:.2f}M"
            self.info.context = cfg.ctx
            self.info.weight_path = str(mp)
            meta_path = Path(str(mp) + ".json")
            if meta_path.exists():
                self.info.extra["training"] = json.loads(meta_path.read_text())
        except Exception as e:  # corrupt checkpoint must not crash KAIRO
            self.info.notes += f" Failed to load checkpoint: {e}"
            log.error("nano checkpoint load failed: %s", e)

    # ------------------------------------------------------------------ render
    def _render(self, messages: Sequence[Message]) -> list[int]:
        assert self.tok
        ids: list[int] = [self.tok.specials["<|bos|>"]]
        for m in messages:
            role = m.get("role", "user")
            tag = {"user": USER, "assistant": ASSISTANT, "system": SYSTEM, "tool": TOOL}.get(role, USER)
            content = str(m.get("content", ""))[:2000]
            ids += self.tok.encode(tag, allowed_special=[tag]) + self.tok.encode(content)
            ids.append(self.tok.specials[EOS])
        ids += self.tok.encode(ASSISTANT, allowed_special=[ASSISTANT])
        return ids

    def complete(self, messages: Sequence[Message], cfg: GenerationConfig) -> str:
        return "".join(self.stream(messages, cfg))

    def stream(self, messages: Sequence[Message], cfg: GenerationConfig) -> Iterator[str]:
        if not (self.model and self.tok):
            raise ProviderError("Nano model is not trained/loaded. "
                                "Run: python -m kairo.lab.train --preset nano-1")
        prompt = self._render(messages)
        # Context window is tiny; keep the tail so the newest instruction survives.
        prompt = prompt[-self.model.cfg.ctx:]
        produced: list[int] = []
        stop_ids = {self.tok.specials[EOS]}
        with self._lock:
            for _ in range(cfg.max_tokens):
                if len(prompt) >= self.model.cfg.ctx:
                    break
                window = prompt[-self.model.cfg.ctx:]
                import numpy as np
                logits = self.model.forward(np.array([window], dtype=np.int64)).data[0, -1]
                nxt = int(logits.argmax()) if cfg.temperature <= 0 else self._sample(
                    logits, prompt, cfg)
                if nxt in stop_ids:
                    break
                prompt.append(nxt)
                piece = self.tok.decode([nxt])
                if piece:
                    produced.append(nxt)
                    yield piece

    def _sample(self, logits, history: list[int], cfg: GenerationConfig) -> int:
        import numpy as np
        from .nano import _apply_sampling
        p = _apply_sampling(logits.astype(np.float64), history, cfg.temperature,
                            cfg.top_k, cfg.top_p, cfg.repetition_penalty)
        return int(np.random.default_rng(cfg.seed + len(history)).choice(len(p), p=p))

    def count_tokens(self, text: str) -> int:
        if not self.tok:
            return max(1, len(text) // 4)
        return len(self.tok.encode(text))

    def health(self) -> tuple[bool, str]:
        if self.info.available and self.model:
            return True, f"loaded {self.model.count_params()} params from {self.info.weight_path}"
        return False, "checkpoint missing"
