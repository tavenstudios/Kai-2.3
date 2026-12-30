"""Model registry, selection policy and health reporting.

Selection policy (measured, not assumed — see docs/MODEL_SELECTION.md):
  1. An attached hosted/self-hosted OpenAI-compatible endpoint wins when it has
     passed the capability battery.
  2. A GGUF in models/ is next (in-process, offline-capable).
  3. KAIRO's own nano checkpoint last (demo tier, pipeline verification).

Tier policy: third-party models start as `unverified`. The tier becomes `capable`
only when `lab/verify.py` has produced a passing verdict that is stored against the
model's fingerprint, and any change to that fingerprint invalidates it. KAIRO never
silently upgrades a tier, and the orchestrator gates on it.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Iterator, Sequence

from .base import (GenerationConfig, Message, ModelInfo, Provider, ProviderError,
                   TIER_CAPABLE, TIER_DEMO, TIER_UNVERIFIED)
from .nano_provider import NanoProvider
from .openai_compat import OpenAICompatProvider
from .gguf import GGUFProvider, discover_gguf_models
from ..config import settings
from ..memory.store import store
from ..util import get_logger, short_hash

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

            # 2) local GGUF weights (metadata read from each file; lazy load)
            for path, info in discover_gguf_models():
                try:
                    prov = GGUFProvider(path, info)
                    self._providers[prov.info.id] = prov
                except Exception as e:
                    log.error("gguf provider init failed for %s: %s", path, e)

            # 3) hosted endpoints: environment-configured and runtime-attached
            hosted: list[dict] = []
            if settings.openai_compat_endpoint:
                hosted.append({
                    "id": settings.openai_compat_model or "attached-model",
                    "base_url": settings.openai_compat_endpoint,
                    "model_name": settings.openai_compat_model or "attached-model",
                    "api_key": settings.openai_compat_key,
                    "label": "Endpoint (environment)",
                    "context": 32768,
                })
            for row in store.list_attached_models(include_secret=True):
                hosted.append({
                    "id": row["id"], "base_url": row["base_url"],
                    "model_name": row["model_name"], "api_key": row.get("api_key", ""),
                    "label": row.get("label") or row["model_name"],
                    "context": int(row.get("context") or 32768),
                })
            for h in hosted:
                info = ModelInfo(
                    id=h["id"], label=f"{h['label']} · {h['model_name']}",
                    provider="openai-compatible",
                    params="declared by endpoint (unverified)",
                    context=h["context"], tier=TIER_UNVERIFIED,
                    license="governed by the serving deployment — KAIRO ships no weights",
                    origin=f"OpenAI-compatible endpoint at {h['base_url']}",
                    available=False, supports_tools=False,
                    notes="Capability is unverified until the probe battery is run.")
                self._providers[h["id"]] = OpenAICompatProvider(
                    info, h["base_url"], h["api_key"], h["model_name"])

            # Apply stored verification verdicts, and invalidate them when the model
            # they describe has changed (fingerprint mismatch).
            for mid, prov in self._providers.items():
                self._apply_verification(prov)

            if self._active_id not in self._providers:
                self._active_id = self._pick_default()
            if not self._providers:
                raise ProviderError("no model providers could be constructed")

    # ------------------------------------------------------- verification state
    def _apply_verification(self, provider: Provider) -> None:
        if provider.info.tier == TIER_DEMO:
            return
        record = store.latest_verification(provider.info.id)
        if not record:
            provider.info.tier = TIER_UNVERIFIED
            return
        current = short_hash(json.dumps(provider.info.public(), sort_keys=True), 12)
        if record["fingerprint"] != current:
            provider.info.tier = TIER_UNVERIFIED
            provider.info.notes = ("verification was for a different build of this model; "
                                   "re-run the probe battery")
            provider.info.verified_at = ""
            return
        provider.info.tier = record["verdict"]
        provider.info.verified_at = record["created_at"]
        provider.info.verify_score = record["score"]

    def verify(self, model_id: str | None = None) -> dict:
        """Run the capability battery, store the verdict, apply it."""
        from ..lab.verify import verify_provider
        provider = self.get(model_id)
        report = verify_provider(provider)
        store.add_verification(
            model_id=provider.info.id, fingerprint=report["fingerprint"],
            verdict=report["verdict"], score=report["score"],
            passed=report["verdict"] == TIER_CAPABLE, detail=report)
        with self._lock:
            provider.info.tier = report["verdict"]
            provider.info.verified_at = report["checked_at"]
            provider.info.verify_score = report["score"]
            self._health.pop(provider.info.id, None)
        return report

    # --------------------------------------------------------- runtime attach
    def attach_hosted(self, base_url: str, model_name: str, api_key: str = "",
                      label: str = "", context: int = 32768,
                      created_by: str | None = None) -> dict:
        if not base_url.startswith(("http://", "https://")):
            raise ProviderError("base_url must start with http:// or https://")
        row = store.add_attached_model(base_url, model_name, api_key, label,
                                       context, created_by)
        self.rebuild()
        return {"attached": row, "models": self.list(), "active": self.active_id}

    def forget(self, model_id: str) -> dict:
        if model_id.startswith("kairo-") or model_id == settings.default_model:
            raise ProviderError("the in-repo checkpoint cannot be removed")
        removed = store.delete_attached_model(model_id)
        self.rebuild()
        if not removed and model_id not in self._providers:
            raise ProviderError(f"unknown model {model_id!r}")
        return {"removed": removed or True, "active": self.active_id}

    def rescan(self) -> dict:
        self.rebuild()
        return {"models": self.list(), "active": self.active_id}

    def details(self) -> dict:
        """Everything the model panel needs, including runtime capability."""
        from .gguf import runtime_report
        return {"models": self.list(), "active": self.active_id,
                "runtime": runtime_report(),
                "verifications": store.list_verifications(10)}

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
