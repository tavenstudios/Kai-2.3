import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tensor import Tensor, embedding_lookup, concat, cross_entropy

rng = np.random.default_rng(0)


def num_grad(fn, x, eps=1e-3):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        fp = fn(x)
        x[idx] = orig - eps
        fm = fn(x)
        x[idx] = orig
        g[idx] = (fp - fm) / (2 * eps)
        it.iternext()
    return g


def check(name, make_fn, shapes, eps=1e-3):
    xs = [rng.standard_normal(s).astype(np.float32) * 0.5 for s in shapes]
    ts = [Tensor(x.copy()) for x in xs]
    out = make_fn(ts)
    if isinstance(out, Tensor) and out.data.size > 1:
        # contract with fixed random weights so that constant-output ops
        # (e.g. softmax rows that sum to 1) still get a non-trivial gradient
        W = rng.standard_normal(out.data.shape).astype(np.float32)
        loss = (out * Tensor(W)).sum()
    else:
        W = None
        loss = out
    loss.backward()
    ok = True
    for i in range(len(xs)):
        def f(xx, i=i):
            arrs = [xs[j].copy() for j in range(len(xs))]
            arrs[i] = xx.copy()
            ts2 = [Tensor(a) for a in arrs]
            o = make_fn(ts2)
            l = (o * Tensor(W)).sum() if W is not None else o
            return float(l.data)
        ng = num_grad(f, xs[i].copy(), eps=eps)
        ag = ts[i].grad
        if ag is None:
            print(f"{name} input{i}: NO GRAD -> FAIL")
            ok = False
            continue
        rel = np.linalg.norm(ng - ag) / (np.linalg.norm(ng) + np.linalg.norm(ag) + 1e-9)
        maxabs = float(np.max(np.abs(ng - ag)))
        print(f"{name:16s} input{i}: rel_err={rel:.2e} max_abs={maxabs:.2e}")
        if rel > 1e-3 and maxabs > 1e-3:
            print(f"  -> FAIL")
            ok = False
    if not ok:
        print(f"{name}: FAIL")
    return ok


all_ok = True
cases = [
    ("add", lambda ts: ts[0] + ts[1], [(3, 4), (3, 4)]),
    ("add_broadcast", lambda ts: ts[0] + ts[1], [(3, 4), (4,)]),
    ("sub", lambda ts: ts[0] - ts[1], [(3, 4), (3, 4)]),
    ("mul", lambda ts: ts[0] * ts[1], [(3, 4), (3, 4)]),
    ("mul_broadcast", lambda ts: ts[0] * ts[1], [(3, 4), (4,)]),
    ("div", lambda ts: ts[0] / (ts[1] + 2.0), [(3, 4), (3, 4)]),
    ("pow", lambda ts: ts[0] ** 2, [(3, 4)]),
    ("matmul2d", lambda ts: ts[0] @ ts[1], [(3, 4), (4, 5)]),
    ("matmul4d", lambda ts: ts[0] @ ts[1], [(2, 3, 4, 5), (2, 3, 5, 4)]),
    ("sum", lambda ts: ts[0].sum(), [(3, 4)]),
    ("mean", lambda ts: ts[0].mean(), [(3, 4)]),
    ("exp", lambda ts: ts[0].exp(), [(3, 4)]),
    ("log", lambda ts: (ts[0] + 2.0).log(), [(3, 4)]),
    ("tanh", lambda ts: ts[0].tanh(), [(3, 4)]),
    ("reshape", lambda ts: ts[0].reshape(12), [(3, 4)]),
    ("transpose", lambda ts: ts[0].transpose(1, 0), [(3, 4)]),
    ("swapaxes", lambda ts: ts[0].swapaxes(0, 1), [(3, 4)]),
    ("slice", lambda ts: ts[0][:, :2], [(3, 4)]),
    ("concat", lambda ts: concat([ts[0], ts[1]], axis=1), [(3, 2), (3, 2)]),
    ("softmax", lambda ts: ts[0].softmax(axis=-1), [(3, 4)]),
    ("gelu", lambda ts: ts[0].gelu(), [(3, 4)]),
    ("layer_norm", lambda ts: ts[0].layer_norm(ts[1], ts[2]), [(3, 4), (4,), (4,)]),
    ("embedding", lambda ts: embedding_lookup(ts[0], np.array([[0, 2], [1, 0]])), [(5, 4)]),
    ("cross_entropy", lambda ts: cross_entropy(ts[0], np.array([[0, 1, 2], [2, 1, 0]])), [(2, 3, 4)]),
    ("attn_chain", lambda ts: _attn_chain(ts), [(2, 3, 3, 4), (2, 3, 3, 4), (1, 3, 3, 4)]),
]
for name, fn, shapes in [
    (n, f, s) for n, f, s in cases
]:
    if name == "attn_chain":
        def make(ts, _f=None):
            q, k, v = ts[0], ts[1], ts[2]
            s = (q @ k.transpose(0, 1, 3, 2)).softmax(axis=-1)
            return (s @ (v * 0.5)).layer_norm() + v
        all_ok &= check(name, make, shapes)
    else:
        all_ok &= check(name, fn, shapes)

print("=" * 50)
print("ALL OPS PASS" if all_ok else "SOME OPS FAILED")
sys.exit(0 if all_ok else 1)
