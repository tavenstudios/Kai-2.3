"""Verify the KV-cache inference path against the autograd forward, and time both."""
import numpy as np, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPT, GPTConfig
from tokenizer import CharTokenizer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ckpt = os.path.join(HERE, "checkpoints")
tok = CharTokenizer.load(os.path.join(ckpt, "tokenizer.json")) if os.path.exists(os.path.join(ckpt, "tokenizer.json")) \
    else CharTokenizer.from_text(open(os.path.join(HERE, "corpus", "chat.txt")).read())
import json
cfg = GPTConfig.from_dict(json.load(open(os.path.join(ckpt, "config.json")))) if os.path.exists(os.path.join(ckpt, "config.json")) \
    else GPTConfig(vocab_size=tok.vocab_size)
m = GPT(cfg, seed=7)
if os.path.exists(os.path.join(ckpt, "model.npz")):
    m.load(os.path.join(ckpt, "model.npz"))
    print(f"loaded checkpoint {os.path.join(ckpt,'model.npz')}")
else:
    print("no checkpoint yet - using random weights")

prompt = tok.encode("User: hello\nMomo:")
# autograd forward logits for the whole prompt
lg = m.forward(np.array([prompt])).data[0, -1]

# KV-cache prefill logits (one step, no tokens generated)
_, kv_logits = m.generate_fast(prompt, 1, tok, temperature=0.0, top_k=0,
                               stop_strings=(), return_logits=True)
kv_first = kv_logits[0]
diff = float(np.max(np.abs(kv_first - lg)))
print(f"autograd logits[:5]  = {np.round(lg[:5], 5)}")
print(f"kv-cache logits[:5]  = {np.round(kv_first[:5], 5)}")
print(f"max |autograd - kv_cache| = {diff:.2e}   (threshold 1e-4)")
assert diff < 1e-4, f"KV cache mismatch: {diff}"

# faithfulness over a full reply: compare token streams greedy KV vs greedy full-recompute
n_new = 60
t0 = time.time(); kv = m.generate_fast(prompt, n_new, tok, temperature=0.0, top_k=0, stop_strings=()); t_kv = time.time() - t0
t0 = time.time(); full = m.generate(np.array(prompt), n_new, tok, temperature=0.0, top_k=0, stop_strings=()); t_full = time.time() - t0
print(f"greedy kv   : {tok.decode(kv)!r}")
print(f"greedy full : {tok.decode(full)!r}")
assert kv == full, "greedy tokens differ between KV cache and full forward"
print(f"KV-cache 60-char reply: {t_kv*1000:.0f} ms")
print(f"full-recompute reply  : {t_full*1000:.0f} ms")
print(f"speedup: {t_full/max(t_kv,1e-9):.1f}x  (threshold 5x)")
assert t_full / max(t_kv, 1e-9) > 5, "KV cache not fast enough"
print("KV CACHE TEST PASS")
