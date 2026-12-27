"""Autograd + transformer correctness.

The gradient check is the load-bearing test: if reverse-mode differentiation is
wrong, every training result KAIRO reports is meaningless.
"""
from __future__ import annotations

import numpy as np
import pytest

from kairo.core import autograd as ag
from kairo.core.autograd import Tensor
from kairo.core.nano import NanoConfig, NanoLM


@pytest.fixture(scope="module")
def f64():
    original = ag.DTYPE
    ag.DTYPE = np.float64
    yield
    ag.DTYPE = original


def test_transformer_gradients_match_finite_differences(f64):
    cfg = NanoConfig(vocab_size=40, d_model=16, n_layers=2, n_heads=2, ctx=12)
    model = NanoLM(cfg, seed=11)
    rng = np.random.default_rng(5)
    idx = rng.integers(0, 40, (2, 10))
    tgt = rng.integers(0, 40, (2, 10))

    def loss() -> float:
        return float(ag.cross_entropy(model.forward(idx), tgt).data)

    ag.cross_entropy(model.forward(idx), tgt).backward()
    worst = 0.0
    for _, p in model.params.items():
        assert p.grad is not None, "every parameter must receive a gradient"
        for _ in range(2):
            i = tuple(rng.integers(0, s) for s in p.shape)
            original = p.data[i]
            eps = 1e-5
            p.data[i] = original + eps
            lp = loss()
            p.data[i] = original - eps
            lm = loss()
            p.data[i] = original
            numeric = (lp - lm) / (2 * eps)
            analytic = float(p.grad[i])
            worst = max(worst, abs(numeric - analytic) / max(1e-9, abs(numeric) + abs(analytic)))
    assert worst < 1e-4, f"gradient mismatch: {worst:.2e}"


def test_primitive_gradients():
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    w = Tensor([[0.5, -0.5], [1.0, 0.25]], requires_grad=True)
    out = ag.matmul(x, w)
    ag.sum_(out).backward()
    # d/dx sum(x@w) = sum over rows of w^T
    assert np.allclose(x.grad, np.array([[0.0, 1.25], [0.0, 1.25]]))
    assert np.allclose(w.grad, np.array([[4.0, 4.0], [6.0, 6.0]]))


def test_softmax_and_layernorm_shapes():
    x = Tensor(np.random.default_rng(0).normal(size=(3, 5)), requires_grad=True)
    g = Tensor(np.ones(5), requires_grad=True)
    b = Tensor(np.zeros(5), requires_grad=True)
    sm = ag.softmax(x)
    assert np.allclose(sm.data.sum(axis=-1), 1.0, atol=1e-6)
    ln = ag.layernorm(x, g, b)
    assert np.allclose(ln.data.mean(axis=-1), 0.0, atol=1e-6)
    assert np.allclose(ln.data.std(axis=-1), 1.0, atol=1e-4)


def test_causal_attention_cannot_see_the_future():
    cfg = NanoConfig(vocab_size=32, d_model=16, n_layers=1, n_heads=2, ctx=8)
    model = NanoLM(cfg, seed=3)
    a = np.array([[1, 2, 3, 4]], dtype=np.int64)
    b = a.copy()
    b[0, -1] = 9  # change the last token only
    logits_a = model.forward(a).data[0]
    logits_b = model.forward(b).data[0]
    # positions before the changed token must be identical (no future leakage)
    assert np.allclose(logits_a[:-1], logits_b[:-1], atol=1e-5)
    assert not np.allclose(logits_a[-1], logits_b[-1], atol=1e-5)


def test_lora_attaches_and_trains_only_adapters():
    cfg = NanoConfig(vocab_size=32, d_model=16, n_layers=2, n_heads=2, ctx=8)
    model = NanoLM(cfg, seed=2)
    base = {k: v.data.copy() for k, v in model.params.items()}
    n = model.attach_lora(rank=4)
    assert n > 0
    trainable = model.trainable("lora")
    assert len(trainable) == 2 * 2 * 4  # layers × projections × (A, B)
    idx = np.array([[1, 2, 3, 4, 5, 6]])
    tgt = np.array([[2, 3, 4, 5, 6, 7]])
    opt = ag.AdamW(trainable, lr=1e-2)
    for _ in range(3):
        loss = ag.cross_entropy(model.forward(idx), tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    # base weights untouched, adapters moved
    for k, v in model.params.items():
        assert np.allclose(v.data, base[k]), f"base weight {k} changed under LoRA"
    moved = any(not np.allclose(A.data, 0) or not np.allclose(B.data, 0)
                for A, B in model.lora.values())
    assert moved, "adapters did not update"


def test_adamw_reduces_loss():
    cfg = NanoConfig(vocab_size=24, d_model=16, n_layers=1, n_heads=2, ctx=8)
    model = NanoLM(cfg, seed=9)
    idx = np.array([[1, 2, 3, 4, 5, 6, 7]])
    tgt = np.array([[2, 3, 4, 5, 6, 7, 8]])
    opt = ag.AdamW(model.params, lr=5e-3)
    first = None
    for i in range(12):
        loss = ag.cross_entropy(model.forward(idx), tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i == 0:
            first = float(loss.data)
    assert float(loss.data) < first * 0.75, "optimiser failed to reduce loss"
