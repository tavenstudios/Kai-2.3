"""Model registry, selection policy and health reporting.

Selection policy (measured, not assumed — see docs/MODEL_SELECTION.md):
  1. An explicitly configured hosted/self-hosted OpenAI-compatible endpoint wins,
     because it is the only path to verified instruction-following on this budget.
  2. A GGUF present in models/ is next (in-process, offline-capable).
  3. KAIRO's own nano checkpoint last (demo tier, pipeline verification).
KAIRO never silently upgrades a tier: the active model's tier gates the
orchestrator's behaviour and is displayed in the UI.
"""
from __future__ import annotations

import threading
import time
from typing import Iterator, Sequence

from .base import (GenerationConfig, Message, ModelInfo, Provider, ProviderError,
                   TIER_CAPABLE, TIER_DEMO)
from .nano_provider import NanoProvider
from .openai_compat import OpenAICompatProvider
from .gguf import GGUFProvider, discover_gguf_models
from ..config import settings
from ..util import get_logger

log = get_logger("kairo.core.registry")

_HEALTH_TTL = 20.0


class Registry:
    def __init__(self) -> None:
        self._providers: dict[str, Provider] = {}
        self._health: dict[str, tuple[float, bool, str]] = {}
        self._lock = threading.RLock()
        self._active_id: str = settings.default_model
        self.rebuild()

    # --------------------------------------------------------------- building
    def rebuild(self) -> None:
        with self._lock:
            self._providers = {}
            # 1) KAIRO's own trained model
            try:
                nano = NanoProvider()
                self._providers[nano.info.id] = nano
            except Exception as e:
                log.error("nano provider init failed: %s", e)

            # 2) local GGUF weights
            for path, info in discover_gguf_models():
                try:
                    prov = GGUFProvider(path, info)
                    self._providers[prov.info.id] = prov
                except Exception as e:
                    log.error("gguf provider init failed for %s: %s", path, e)

            # 3) hosted / self-hosted OpenAI-compatible endpoint
            if settings.openai_compat_endpoint:
                mid = settings.openai_compat_model or "attached-model"
                info = ModelInfo(
                    id=mid, label=f"Attached endpoint · {mid}", provider="openai-compatible",
                    params="declared by operator (unverified)", context=32768,
                    tier=TIER_CAPABLE,
                    license="governed by the serving deployment — KAIRO ships no weights",
                    origin=f"self-hosted / operator-configured endpoint at {settings.openai_compat_endpoint}",
                    available=True, supports_tools=True,
                    notes="Capabilities must be confirmed with the KAIRO benchmark suite before "
                          "they are advertised anywhere in the product.")
                self._providers[mid] = OpenAICompatProvider(
                    info, settings.openai_compat_endpoint,
                    settings.openai_compat_key, mid)

            if self._active_id not in self._providers:
                self._active_id = self._pick_default()
            if not self._providers:
                raise ProviderError("no model providers could be constructed")

    def _pick_default(self) -> str:
        ids = list(self._providers)
        # prefer capable tiers, then the configured default, then anything
        for pid in ids:
            if self._providers[pid].info.tier == TIER_CAPABLE:
                return pid
        return settings.default_model if settings.default_model in ids else (ids[0] if ids else "")

    # --------------------------------------------------------------- querying
    def list(self) -> list[dict]:
        with self._lock:
            return [self._providers[i].info.public() for i in self._providers]

    def get(self, model_id: str | None = None) -> Provider:
        with self._lock:
            mid = model_id or self._active_id
            if mid in self._providers:
                return self._providers[mid]
            provider = self._providers.get(self._active_id)
            if provider is None:
                raise ProviderError("no model available")
            return provider

    @property
    def active_id(self) -> str:
        return self._active_id

    def set_active(self, model_id: str) -> dict:
        with self._lock:
            if model_id not in self._providers:
                raise ProviderError(f"unknown model {model_id!r}")
            self._active_id = model_id
            info = self._providers[model_id].info
        log.info("active model -> %s (%s)", model_id, info.tier)
        return info.public()

    def health(self, model_id: str | None = None, force: bool = False) -> dict:
        provider = self.get(model_id)
        mid = provider.info.id
        with self._lock:
            cached = self._health.get(mid)
            if cached and not force and (time.time() - cached[0]) < _HEALTH_TTL:
                ok, msg = cached[1], cached[2]
            else:
                try:
                    ok, msg = provider.health()
                except Exception as e:
                    ok, msg = False, f"health check raised {e.__class__.__name__}: {e}"
                self._health[mid] = (time.time(), ok, msg)
        return {"model": mid, "ok": ok, "detail": msg, "tier": provider.info.tier,
                "checked_at": time.time()}

    def active_tier(self) -> str:
        try:
            return self.get().info.tier
        except ProviderError:
            return TIER_DEMO

    def capable_available(self) -> bool:
        return any(p.info.tier == TIER_CAPABLE and p.info.available
                   for p in self._providers.values())

    # ------------------------------------------------------------- inference
    def complete(self, messages: Sequence[Message], cfg: GenerationConfig | None = None,
                 model_id: str | None = None) -> tuple[str, str]:
        provider = self.get(model_id)
        text = provider.complete(messages, cfg or GenerationConfig())
        return text, provider.info.id

    def stream(self, messages: Sequence[Message], cfg: GenerationConfig | None = None,
               model_id: str | None = None) -> Iterator[str]:
        provider = self.get(model_id)
        yield from provider.stream(messages, cfg or GenerationConfig())


registry = Registry()
