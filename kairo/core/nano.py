"""NanoGPT-style decoder-only transformer implemented on KAIRO's NumPy autograd.

This is a *real* transformer: learned token + positional embeddings, pre-LayerNorm
blocks, causal multi-head self-attention, GELU MLP, weight-tied output head.
It is trained from scratch inside the sandbox and is therefore honest about what
it is: a small local language model used to prove that KAIRO's inference engine,
tokenizer, streaming, checkpointing, LoRA and evaluation paths genuinely work.

It is NOT a substitute for a frontier model. `capability_tier = "demo"` and the
API/UI surface that fact; a real GGUF or hosted adapter supersedes it the moment
weights are attached (see core/router.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable

import numpy as np

from . import autograd as ag
from .autograd import Tensor

DTYPE_NEG = -1e9


@dataclass
class NanoConfig:
    vocab_size: int = 2048
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ctx: int = 192
    mlp_mult: int = 4
    tied_embeddings: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "NanoConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__annotations__})


def _init(rng: np.random.Generator, shape: tuple[int, ...], std: float = 0.02) -> Tensor:
    return Tensor(rng.normal(0.0, std, size=shape).astype(ag.DTYPE), requires_grad=True)


def _const(arr) -> Tensor:
    return Tensor(np.asarray(arr).astype(ag.DTYPE))


class NanoLM:
    kind = "nano"

    def __init__(self, cfg: NanoConfig, seed: int = 1337):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        d, V, L = cfg.d_model, cfg.vocab_size, cfg.n_layers
        p: dict[str, Tensor] = {
            "tok_emb": _init(rng, (V, d)),
            "pos_emb": _init(rng, (cfg.ctx, d)),
        }
        for i in range(L):
            p[f"b{i}.ln1.g"] = Tensor(np.ones(d, ag.DTYPE), requires_grad=True)
            p[f"b{i}.ln1.b"] = Tensor(np.zeros(d, ag.DTYPE), requires_grad=True)
            p[f"b{i}.attn.wq"] = _init(rng, (d, d), 0.02)
            p[f"b{i}.attn.wk"] = _init(rng, (d, d), 0.02)
            p[f"b{i}.attn.wv"] = _init(rng, (d, d), 0.02)
            p[f"b{i}.attn.wo"] = _init(rng, (d, d), 0.02 / math.sqrt(2 * L))
            p[f"b{i}.ln2.g"] = Tensor(np.ones(d, ag.DTYPE), requires_grad=True)
            p[f"b{i}.ln2.b"] = Tensor(np.zeros(d, ag.DTYPE), requires_grad=True)
            p[f"b{i}.mlp.w1"] = _init(rng, (d, cfg.mlp_mult * d))
            p[f"b{i}.mlp.b1"] = Tensor(np.zeros(cfg.mlp_mult * d, ag.DTYPE), requires_grad=True)
            p[f"b{i}.mlp.w2"] = _init(rng, (cfg.mlp_mult * d, d), 0.02 / math.sqrt(2 * L))
            p[f"b{i}.mlp.b2"] = Tensor(np.zeros(d, ag.DTYPE), requires_grad=True)
        p["lnf.g"] = Tensor(np.ones(d, ag.DTYPE), requires_grad=True)
        p["lnf.b"] = Tensor(np.zeros(d, ag.DTYPE), requires_grad=True)
        self.params = p
        # LoRA adapters: name -> (A, B) tensors, injected at attention projections.
        self.lora: dict[str, tuple[Tensor, Tensor]] = {}
        self.lora_scale = 1.0
        self.trainable_names: list[str] = list(p.keys())

    # ------------------------------------------------------------- utilities
    def count_params(self) -> int:
        n = sum(v.data.size for v in self.params.values())
        return n

    def _lin(self, x: Tensor, name: str, weight_key: str) -> Tensor:
        y = ag.matmul(x, self.params[weight_key])
        if name in self.lora:
            A, B = self.lora[name]
            y = ag.add(y, ag.scalar_mul(ag.matmul(ag.matmul(x, A), B), self.lora_scale))
        return y

    def attach_lora(self, rank: int = 8, alpha: float = 16.0, seed: int = 7) -> int:
        """Freeze base weights, attach low-rank adapters to all attention projections."""
        rng = np.random.default_rng(seed)
        d = self.cfg.d_model
        for k in self.params:
            self.params[k].requires_grad = False
        for i in range(self.cfg.n_layers):
            for proj in ("wq", "wk", "wv", "wo"):
                key = f"b{i}.attn.{proj}"
                A = _init(rng, (d, rank), 0.02)
                B = Tensor(np.zeros((rank, d), ag.DTYPE), requires_grad=True)
                self.lora[key] = (A, B)
        self.lora_scale = alpha / rank
        return sum(A.data.size + B.data.size for A, B in self.lora.values())

    def lora_params(self) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for k, (A, B) in self.lora.items():
            out[f"lora.{k}.A"] = A
            out[f"lora.{k}.B"] = B
        return out

    def trainable(self, mode: str = "full") -> dict[str, Tensor]:
        if mode == "lora" and self.lora:
            return self.lora_params()
        return self.params

    # --------------------------------------------------------------- forward
    def forward(self, idx: np.ndarray) -> Tensor:
        cfg = self.cfg
        B, T = idx.shape
        assert T <= cfg.ctx, f"sequence {T} exceeds context {cfg.ctx}"
        d, H = cfg.d_model, cfg.n_heads
        hd = d // H
        mask = np.triu(np.ones((T, T), ag.DTYPE), k=1) * DTYPE_NEG
        mask = mask.reshape(1, 1, T, T)
        mask_t = _const(mask)

        x = ag.add(ag.embed(self.params["tok_emb"], idx),
                   ag.reshape(ag.slice_embed(self.params["pos_emb"], T), 1, T, d))
        for i in range(cfg.n_layers):
            h = ag.layernorm(x, self.params[f"b{i}.ln1.g"], self.params[f"b{i}.ln1.b"])
            q = self._lin(h, f"b{i}.attn.wq", f"b{i}.attn.wq")
            k = self._lin(h, f"b{i}.attn.wk", f"b{i}.attn.wk")
            v = self._lin(h, f"b{i}.attn.wv", f"b{i}.attn.wv")
            qh = ag.transpose(ag.reshape(q, B, T, H, hd), (0, 2, 1, 3))
            kh = ag.transpose(ag.reshape(k, B, T, H, hd), (0, 2, 3, 1))
            vh = ag.transpose(ag.reshape(v, B, T, H, hd), (0, 2, 1, 3))
            scores = ag.scalar_mul(ag.matmul(qh, kh), 1.0 / math.sqrt(hd))
            scores = ag.add(scores, mask_t)
            att = ag.softmax(scores, axis=-1)
            ctx = ag.matmul(att, vh)                                   # (B,H,T,hd)
            merged = ag.reshape(ag.transpose(ctx, (0, 2, 1, 3)), B, T, d)
            x = ag.add(x, self._lin(merged, f"b{i}.attn.wo", f"b{i}.attn.wo"))

            h2 = ag.layernorm(x, self.params[f"b{i}.ln2.g"], self.params[f"b{i}.ln2.b"])
            m = ag.matmul(h2, self.params[f"b{i}.mlp.w1"])
            m = ag.add(m, ag.reshape(self.params[f"b{i}.mlp.b1"], 1, 1, -1))
            m = ag.gelu(m)
            m = ag.matmul(m, self.params[f"b{i}.mlp.w2"])
            m = ag.add(m, ag.reshape(self.params[f"b{i}.mlp.b2"], 1, 1, -1))
            x = ag.add(x, m)

        x = ag.layernorm(x, self.params["lnf.g"], self.params["lnf.b"])
        if cfg.tied_embeddings:
            logits = ag.matmul(x, ag.transpose(self.params["tok_emb"], (1, 0)))
        else:
            logits = ag.matmul(x, self.params["head"])
        return logits

    # ------------------------------------------------------------ generation
    def generate(self, idx: list[int], max_new_tokens: int = 128, temperature: float = 0.8,
                 top_k: int = 40, top_p: float = 0.95, repetition_penalty: float = 1.1,
                 stop_ids: set[int] | None = None, seed: int = 0,
                 on_token: Callable[[int], None] | None = None,
                 should_stop: Callable[[], bool] | None = None) -> list[int]:
        rng = np.random.default_rng(seed)
        stop_ids = stop_ids or set()
        out = list(idx)
        for _ in range(max_new_tokens):
            if should_stop and should_stop():
                break
            window = np.array([out[-self.cfg.ctx:]], dtype=np.int64)
            logits = self.forward(window).data[0, -1].astype(np.float64)
            logits = _apply_sampling(logits, out, temperature, top_k, top_p, repetition_penalty)
            nxt = int(rng.choice(len(logits), p=logits))
            out.append(nxt)
            if on_token:
                on_token(nxt)
            if nxt in stop_ids:
                break
        return out

    # ----------------------------------------------------------- persistence
    def save(self, path: Path, meta: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrs = {f"p::{k}": v.data for k, v in self.params.items()}
        for k, (A, B) in self.lora.items():
            arrs[f"lora::{k}::A"] = A.data
            arrs[f"lora::{k}::B"] = B.data
        np.savez_compressed(path, **arrs)
        if meta is not None:
            import json
            Path(str(path) + ".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path, cfg: NanoConfig) -> "NanoLM":
        m = cls(cfg)
        with np.load(Path(path)) as z:
            for key in z.files:
                if key.startswith("p::"):
                    name = key[3:]
                    if name in m.params:
                        m.params[name].data = z[key].astype(np.float32)
                elif key.startswith("lora::"):
                    _, name, which = key.split("::")
                    if name not in m.lora:
                        r = z[key].shape[1]
                        d = z[key].shape[0] if which == "A" else z[key].shape[1]
                        m.lora[name] = (Tensor(np.zeros((d, r), ag.DTYPE), True),
                                        Tensor(np.zeros((r, d), ag.DTYPE), True))
                    A, B = m.lora[name]
                    if which == "A":
                        A.data = z[key].astype(np.float32)
                    else:
                        B.data = z[key].astype(np.float32)
        m.lora_scale = 1.0
        return m


def _apply_sampling(logits: np.ndarray, history: list[int], temperature: float,
                    top_k: int, top_p: float, rep_penalty: float) -> np.ndarray:
    if rep_penalty and rep_penalty != 1.0:
        seen = set(history[-256:])
        for t in seen:
            if 0 <= t < len(logits):
                logits[t] = logits[t] / rep_penalty if logits[t] > 0 else logits[t] * rep_penalty
    if temperature <= 0:
        out = np.zeros_like(logits)
        out[int(logits.argmax())] = 1.0
        return out
    logits = logits / temperature
    if top_k and top_k > 0:
        k = min(top_k, len(logits))
        thresh = np.partition(logits, -k)[-k]
        logits = np.where(logits < thresh, -np.inf, logits)
    e = np.exp(logits - logits.max())
    probs = e / e.sum()
    if top_p and 0 < top_p < 1.0:
        order = np.argsort(-probs)
        cum = np.cumsum(probs[order])
        keep = order[: int(np.searchsorted(cum, top_p) + 1)]
        mask = np.zeros_like(probs, dtype=bool)
        mask[keep] = True
        probs = np.where(mask, probs, 0.0)
    s = probs.sum()
    return probs / s if s > 0 else probs
