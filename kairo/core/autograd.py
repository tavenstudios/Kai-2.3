"""Minimal reverse-mode autodiff over NumPy — KAIRO's zero-dependency training core.

Why hand-rolled: the target environment has 2 vCPU / 3.8 GiB RAM / no GPU and no
access to CUDA PyTorch wheels. A ~250-line autograd engine keeps the training
pipeline fully reproducible with `pip install numpy`, and is enough to train the
in-sandbox transformer and LoRA adapters honestly. For GPU-scale fine-tuning of
1.5B+ models, KAIRO's lab module delegates to torch/peft (see lab/torch_train.py).

Everything here is intentionally small, explicit and testable.
"""
from __future__ import annotations

import numpy as np
from typing import Callable, Iterable, Sequence

# Global compute precision. float32 for speed; tests switch to float64 to verify
# gradients against finite differences.
DTYPE = np.float32


class Tensor:
    __slots__ = ("data", "grad", "requires_grad", "_backward", "_prev", "name")

    def __init__(self, data, requires_grad: bool = False, name: str = ""):
        self.data = np.asarray(data, dtype=DTYPE)
        self.grad: np.ndarray | None = None
        self.requires_grad = requires_grad
        self._backward: Callable[[], None] = lambda: None
        self._prev: tuple[Tensor, ...] = ()
        self.name = name

    # -- helpers ---------------------------------------------------------
    @property
    def shape(self):
        return self.data.shape

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad}{', ' + self.name if self.name else ''})"

    def zero_grad(self) -> None:
        self.grad = None

    def _accumulate(self, g: np.ndarray) -> None:
        if not self.requires_grad:
            return
        g = np.asarray(g, dtype=DTYPE)
        if g.shape != self.data.shape:
            g = np.broadcast_to(g, self.data.shape).astype(DTYPE)
        self.grad = g.copy() if self.grad is None else self.grad + g

    # -- backward --------------------------------------------------------
    def backward(self, grad: np.ndarray | None = None) -> None:
        topo: list[Tensor] = []
        seen: set[int] = set()

        def build(t: Tensor) -> None:
            if id(t) in seen:
                return
            seen.add(id(t))
            for p in t._prev:
                build(p)
            topo.append(t)

        build(self)
        if grad is None:
            assert self.data.size == 1, "backward() needs a grad for non-scalars"
            grad = np.ones_like(self.data)
        self.grad = np.asarray(grad, dtype=DTYPE).reshape(self.data.shape)
        for t in reversed(topo):
            if t.grad is not None:
                t._backward()


def _op(out_data, parents: Sequence[Tensor], backward: Callable[[np.ndarray], None],
        requires_grad: bool) -> Tensor:
    out = Tensor(out_data, requires_grad=requires_grad)
    out._prev = tuple(parents)
    out._backward = lambda: backward(out.grad) if out.grad is not None else None
    return out


def _broadcast_reduce(g: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum `g` down to `shape`, undoing numpy broadcasting."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g


# ------------------------------------------------------------------ primitives
def add(a: Tensor, b: Tensor) -> Tensor:
    rg = a.requires_grad or b.requires_grad
    def _bw(g):
        if a.requires_grad:
            a._accumulate(_broadcast_reduce(g, a.shape))
        if b.requires_grad:
            b._accumulate(_broadcast_reduce(g, b.shape))
    return _op(a.data + b.data, (a, b), _bw, rg)


def mul(a: Tensor, b: Tensor) -> Tensor:
    rg = a.requires_grad or b.requires_grad
    def _bw(g):
        if a.requires_grad:
            a._accumulate(_broadcast_reduce(g * b.data, a.shape))
        if b.requires_grad:
            b._accumulate(_broadcast_reduce(g * a.data, b.shape))
    return _op(a.data * b.data, (a, b), _bw, rg)


def scalar_mul(a: Tensor, k: float) -> Tensor:
    rg = a.requires_grad
    return _op(a.data * k, (a,), lambda g: a._accumulate(g * k), rg)


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """Batched matmul with (…, n, m) @ (…, m, p) semantics."""
    rg = a.requires_grad or b.requires_grad
    def _bw(g):
        if a.requires_grad:
            bT = np.swapaxes(b.data, -1, -2)
            a._accumulate(_broadcast_reduce(np.matmul(g, bT), a.shape))
        if b.requires_grad:
            aT = np.swapaxes(a.data, -1, -2)
            b._accumulate(_broadcast_reduce(np.matmul(aT, g), b.shape))
    return _op(np.matmul(a.data, b.data), (a, b), _bw, rg)


def reshape(a: Tensor, *shape: int) -> Tensor:
    rg = a.requires_grad
    return _op(a.data.reshape(*shape), (a,), lambda g: a._accumulate(g.reshape(a.shape)), rg)


def transpose(a: Tensor, axes: Iterable[int]) -> Tensor:
    axes = tuple(axes)
    rg = a.requires_grad
    inv = tuple(np.argsort(axes))
    return _op(np.transpose(a.data, axes), (a,), lambda g: a._accumulate(np.transpose(g, inv)), rg)


def sum_(a: Tensor, axis=None, keepdims: bool = False) -> Tensor:
    rg = a.requires_grad
    def _bw(g):
        if axis is not None and not keepdims:
            g = np.expand_dims(g, axis)
        a._accumulate(np.broadcast_to(g, a.shape))
    return _op(a.data.sum(axis=axis, keepdims=keepdims), (a,), _bw, rg)


def mean(a: Tensor, axis=None, keepdims: bool = False) -> Tensor:
    n = a.data.size if axis is None else a.data.shape[axis]
    return scalar_mul(sum_(a, axis=axis, keepdims=keepdims), 1.0 / max(1, n))


def gelu(a: Tensor) -> Tensor:
    x = a.data
    c = DTYPE(np.sqrt(2.0 / np.pi))
    inner = c * (x + DTYPE(0.044715) * x ** 3)
    t = np.tanh(inner)
    out = 0.5 * x * (1.0 + t)
    rg = a.requires_grad
    def _bw(g):
        dinner = c * (1.0 + 3 * DTYPE(0.044715) * x ** 2)
        dtanh = 1.0 - t ** 2
        a._accumulate(g * (0.5 * (1.0 + t) + 0.5 * x * dtanh * dinner))
    return _op(out, (a,), _bw, rg)


def softmax(a: Tensor, axis: int = -1) -> Tensor:
    x = a.data - a.data.max(axis=axis, keepdims=True)
    e = np.exp(x)
    s = e / e.sum(axis=axis, keepdims=True)
    rg = a.requires_grad
    def _bw(g):
        a._accumulate(s * (g - (g * s).sum(axis=axis, keepdims=True)))
    return _op(s, (a,), _bw, rg)


def layernorm(a: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor:
    x = a.data
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv
    out = xhat * gamma.data + beta.data
    rg = a.requires_grad or gamma.requires_grad or beta.requires_grad
    def _bw(g):
        if beta.requires_grad:
            beta._accumulate(_broadcast_reduce(g, beta.shape))
        if gamma.requires_grad:
            gamma._accumulate(_broadcast_reduce(g * xhat, gamma.shape))
        if a.requires_grad:
            n = x.shape[-1]
            dxhat = g * gamma.data
            da = inv * (dxhat - dxhat.mean(axis=-1, keepdims=True)
                        - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True))
            a._accumulate(da)
    return _op(out, (a, gamma, beta), _bw, rg)


def embed(weight: Tensor, idx: np.ndarray) -> Tensor:
    """Row gather. `idx` is an integer array of shape (B, T)."""
    out = weight.data[idx]
    rg = weight.requires_grad
    def _bw(g):
        gw = np.zeros_like(weight.data)
        np.add.at(gw, idx.reshape(-1), g.reshape(-1, weight.data.shape[-1]))
        weight._accumulate(gw)
    return _op(out, (weight,), _bw, rg)


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean token-level NLL. logits: (B, T, V) or (N, V); targets ints."""
    flat = logits.data.reshape(-1, logits.data.shape[-1])
    tgt = targets.reshape(-1)
    shifted = flat - flat.max(axis=-1, keepdims=True)
    logZ = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    logp = shifted - logZ
    n = tgt.shape[0]
    rows = np.arange(n)
    loss = -logp[rows, tgt].mean()
    rg = logits.requires_grad
    def _bw(g):
        d = np.exp(logp)
        d[rows, tgt] -= 1.0
        d *= (g / n)
        logits._accumulate(d.reshape(logits.shape))
    return _op(DTYPE(loss), (logits,), _bw, rg)


def slice_embed(weight: Tensor, n: int) -> Tensor:
    """First `n` rows of an embedding table, with gradients flowing back into it."""
    out = weight.data[:n]
    rg = weight.requires_grad
    def _bw(g):
        gw = np.zeros_like(weight.data)
        gw[:n] = g.reshape(n, weight.data.shape[-1])
        weight._accumulate(gw)
    return _op(out, (weight,), _bw, rg)


# ------------------------------------------------------------------- optimizer
class AdamW:
    """AdamW with decoupled weight decay and global-norm gradient clipping."""

    def __init__(self, params: dict[str, Tensor], lr: float = 3e-3,
                 betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8,
                 weight_decay: float = 0.01, clip: float = 1.0):
        self.params = params
        self.lr, self.betas, self.eps = lr, betas, eps
        self.wd, self.clip = weight_decay, clip
        self.m = {k: np.zeros_like(p.data) for k, p in params.items()}
        self.v = {k: np.zeros_like(p.data) for k, p in params.items()}
        self.t = 0

    def step(self) -> float:
        self.t += 1
        total = 0.0
        for p in self.params.values():
            if p.grad is not None:
                total += float((p.grad ** 2).sum())
        norm = float(np.sqrt(total))
        scale = min(1.0, self.clip / (norm + 1e-6))
        for k, p in self.params.items():
            if p.grad is None:
                continue
            g = p.grad * scale
            self.m[k] = self.betas[0] * self.m[k] + (1 - self.betas[0]) * g
            self.v[k] = self.betas[1] * self.v[k] + (1 - self.betas[1]) * g * g
            mh = self.m[k] / (1 - self.betas[0] ** self.t)
            vh = self.v[k] / (1 - self.betas[1] ** self.t)
            p.data -= (self.lr * mh / (np.sqrt(vh) + self.eps)).astype(p.data.dtype)
            if self.wd and p.data.ndim >= 2:
                p.data -= (self.lr * self.wd * p.data).astype(p.data.dtype)
        return norm

    def zero_grad(self) -> None:
        for p in self.params.values():
            p.grad = None
