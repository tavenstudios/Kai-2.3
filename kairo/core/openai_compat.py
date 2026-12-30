"""OpenAI-compatible chat adapter.

One adapter, many independent serving stacks: llama.cpp's server, vLLM, SGLang,
TGI (with the OpenAI shim), Ollama, or a self-hosted gateway. This is how KAIRO
gets real instruction-following intelligence without depending on one proprietary
vendor — point KAIRO_OPENAI_URL at hardware you control.
"""
from __future__ import annotations

import json
import time
from typing import Iterator, Sequence

import httpx

from .base import GenerationConfig, Message, ModelInfo, Provider, ProviderError, TIER_CAPABLE
from ..util import get_logger

log = get_logger("kairo.core.openai_compat")


class OpenAICompatProvider(Provider):
    def __init__(self, info: ModelInfo, base_url: str, api_key: str = "",
                 model_name: str = "", timeout: float = 180.0, retries: int = 2):
        self.info = info
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name or info.id
        self.timeout = timeout
        self.retries = retries

    # ------------------------------------------------------------------ utils
    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _payload(self, messages: Sequence[Message], cfg: GenerationConfig, stream: bool) -> dict:
        p = {
            "model": self.model_name,
            "messages": [{"role": m.get("role", "user"), "content": m.get("content", "")}
                         for m in messages],
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "max_tokens": cfg.max_tokens,
            "stream": stream,
        }
        if cfg.stop:
            p["stop"] = list(cfg.stop)
        return p

    # ------------------------------------------------------------- completion
    def complete(self, messages: Sequence[Message], cfg: GenerationConfig) -> str:
        url = f"{self.base_url}/chat/completions"
        last = ""
        for attempt in range(self.retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as c:
                    r = c.post(url, headers=self._headers(),
                               json=self._payload(messages, cfg, False))
            except httpx.HTTPError as e:
                last = f"endpoint unreachable: {e.__class__.__name__}: {e}"
                if attempt < self.retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise ProviderError(last) from e
            if r.status_code < 400:
                break
            last = f"endpoint returned HTTP {r.status_code}: {r.text[:300]}"
            # 4xx other than 429 will not improve on retry — fail fast and honestly.
            if r.status_code < 500 and r.status_code != 429:
                raise ProviderError(last)
            if attempt < self.retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise ProviderError(last)
        try:
            data = r.json()
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            raise ProviderError(f"malformed completion payload: {e}") from e

    # ----------------------------------------------------------------- stream
    def stream(self, messages: Sequence[Message], cfg: GenerationConfig) -> Iterator[str]:
        url = f"{self.base_url}/chat/completions"
        try:
            with httpx.Client(timeout=httpx.Timeout(self.timeout, connect=15.0)) as c:
                with c.stream("POST", url, headers=self._headers(),
                              json=self._payload(messages, cfg, True)) as r:
                    if r.status_code >= 400:
                        body = r.read().decode("utf-8", "replace")[:400]
                        raise ProviderError(f"endpoint returned HTTP {r.status_code}: {body}")
                    for line in r.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        chunk = line[5:].strip()
                        if chunk == "[DONE]":
                            break
                        try:
                            obj = json.loads(chunk)
                            delta = obj["choices"][0].get("delta", {}).get("content")
                        except (json.JSONDecodeError, KeyError, IndexError):
                            continue
                        if delta:
                            yield delta
        except httpx.HTTPError as e:
            raise ProviderError(f"stream failed: {e.__class__.__name__}: {e}") from e

    # ----------------------------------------------------------------- health
    def health(self) -> tuple[bool, str]:
        try:
            with httpx.Client(timeout=8.0) as c:
                r = c.get(f"{self.base_url}/models", headers=self._headers())
                if r.status_code < 400:
                    ids = [m.get("id") for m in (r.json().get("data") or [])]
                    self.info.available = True
                    return True, f"reachable; advertised models: {ids[:6]}"
                # some servers don't implement /models; probe with 1-token completion
        except httpx.HTTPError:
            self.info.available = False
            return False, "endpoint unreachable"
        try:
            self.complete([{"role": "user", "content": "ping"}],
                          GenerationConfig(max_tokens=1, temperature=0.0))
            self.info.available = True
            return True, "reachable (no /models route)"
        except ProviderError as e:
            self.info.available = False
            return False, str(e)[:200]

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)
