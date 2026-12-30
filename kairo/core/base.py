"""Provider-agnostic model interface (KAIRO Core).

Everything that generates tokens implements `Provider`. KAIRO never assumes a
particular model family, tokenizer or serving stack, and never pretends that a
model's capabilities are known without measuring them (see lab/eval.py).
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Iterator, Sequence

Message = dict  # {"role": "user"|"assistant"|"system"|"tool", "content": str}

# Capability tiers gate what the orchestrator is allowed to claim.
#   demo    — pipeline-verification model (small, trained in-sandbox). Cannot plan.
#   capable — instruction-tuned model with verified tool-calling ability.
TIER_DEMO = "demo"            # in-repo pipeline checkpoint; never a chat model
TIER_UNVERIFIED = "unverified"  # real weights/endpoint, capability not yet measured
TIER_CAPABLE = "capable"      # passed the probe battery; see lab/verify.py


@dataclass
class GenerationConfig:
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 40
    repetition_penalty: float = 1.08
    stop: tuple[str, ...] = ()
    seed: int = 0


@dataclass
class ModelInfo:
    id: str
    label: str
    provider: str
    params: str
    context: int
    tier: str = TIER_DEMO
    license: str = ""
    origin: str = ""
    available: bool = False
    notes: str = ""
    supports_tools: bool = False
    weight_path: str = ""
    architecture: str = ""
    quant: str = ""
    file_bytes: int = 0
    verified_at: str = ""
    verify_score: float = 0.0
    extra: dict = field(default_factory=dict)

    def public(self) -> dict:
        return {
            "id": self.id, "label": self.label, "provider": self.provider,
            "params": self.params, "context": self.context, "tier": self.tier,
            "license": self.license, "origin": self.origin,
            "available": self.available, "notes": self.notes,
            "supports_tools": self.supports_tools, "weight_path": self.weight_path,
            "architecture": self.architecture, "quant": self.quant,
            "file_bytes": self.file_bytes, "verified_at": self.verified_at,
            "verify_score": self.verify_score,
            **self.extra,
        }


class ProviderError(RuntimeError):
    """Raised for any provider failure; always surfaced to the user honestly."""


class Provider(abc.ABC):
    """A token generator. Implementations must stream and must health-check."""

    info: ModelInfo

    @abc.abstractmethod
    def complete(self, messages: Sequence[Message], cfg: GenerationConfig) -> str: ...

    @abc.abstractmethod
    def stream(self, messages: Sequence[Message], cfg: GenerationConfig) -> Iterator[str]: ...

    def health(self) -> tuple[bool, str]:
        return (self.info.available, "ok" if self.info.available else "not configured")

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def fingerprint(self) -> dict:
        return {"id": self.info.id, "provider": self.info.provider,
                "params": self.info.params, "tier": self.info.tier,
                "origin": self.info.origin}
