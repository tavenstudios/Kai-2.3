# Momo — a tiny chat LLM written from scratch in NumPy

A complete, working, character-level GPT chat model — autograd engine, transformer,
AdamW, tokenizer, training loop, evaluation and a browser chat UI — with **no deep
learning framework at all**. NumPy is the only dependency. The weights are trained from
random initialisation inside an ordinary 2-core / 2 GB cloud sandbox and committed to
this repository (~2 MB).

```
  corpus/chat.txt            char tokenizer          tensors (B,T) + targets
  1,700+ lines of             70 characters           next-char prediction
  "User: … / Momo: …"        encode / decode
        │                          │                          │
        └──────────►  train.py  ───┴──►  tensor.py  (autograd)  ──►  model.py
                        │                 reverse-mode AD             5-layer
                        │                 float32 NumPy               decoder GPT
                        ▼                        │                     │
              checkpoints/model.npz  ◄───────────┴─────────────────────┘
                        │
                        ├──►  eval.py   val loss · ppl · bits/char · terminal REPL
                        └──►  app.py    stdlib HTTP server  ──►  web/index.html
                                          / · /api/chat · /api/status
```

## Model configuration

| Field | Value |
|---|---|
| Architecture | decoder-only transformer, GPT-2 style pre-LayerNorm |
| Parameters | **578,400** |
| Layers / heads | 5 / 4 |
| Embedding width | 96 (head dim 24) |
| Context (`block_size`) | 128 characters |
| Vocabulary | 70 characters, character-level |
| Weight tying | token embedding ↔ output head |
| Position encoding | learned absolute embeddings |
| Activation | GELU (tanh approximation) |
| Optimiser | AdamW, lr 6e-3 → cosine, betas 0.9/0.95, wd 0.02, clip 1.0 |
| Runtime | 1 process, NumPy only, ~0.4 GB peak RSS while training |

## Two-stage training (real numbers from this repo's run)

| Stage | Objective | Steps | Batch × block | LR | Train loss | Val loss |
|---|---|---|---|---|---|---|
| 1 — pretrain | random windows over the corpus | 3,500 | 6 × 128 | 6e-3 | `TRAIN1` | `VAL1` |
| 2 — align (`--align`) | every window starts exactly at a `User:` boundary | 2,200 | 6 × 128 | 2e-3 | `TRAIN2` | `VAL2` |

Stage 2 is what makes Momo answer the **last** user line. In stage 1 a window can begin
mid-exchange, so the model is happy continuing whatever sentence it is given. In stage 2
every training window begins at `User:`, which teaches the model that the text right
after `Momo:` is the reply to the line that came just before it.

Logs are written to `checkpoints/run_stage1.log` and `checkpoints/run_stage2.log`.

## Quick start

```bash
python3 -m pip install numpy          # the only dependency
python3 tests/test_gradients.py       # 25 numerical gradient checks
python3 tests/test_kv_cache.py        # KV cache == autograd logits, speedup check
python3 app.py                        # http://localhost:8000
python3 eval.py --check               # val loss + acceptance transcript
python3 eval.py --chat                # terminal REPL
```

Train from scratch (≈35 minutes on 2 slow cores):

```bash
python3 make_corpus.py
python3 train.py --steps 3500 --layers 5 --embd 96 --heads 4 --block 128 --batch 6
python3 train.py --resume --align --lr 2e-3 --steps 2200
```

`--preset nano|tiny|small|medium` sets layers/embd/heads/block/batch together
(`small` is the default shape used here).

## Files

| File | What it is |
|---|---|
| `tensor.py` | reverse-mode autograd over float32 NumPy: broadcasting-aware reductions, batched matmul, scatter-add, fused softmax/layer-norm/GELU/cross-entropy |
| `model.py` | the transformer, sampling (temperature / top-k / repetition penalty / stop strings) and `generate_fast` (KV-cache inference) |
| `optim.py` | AdamW with decoupled weight decay, global-norm clipping, warmup + cosine LR |
| `tokenizer.py` | character tokenizer (`encode`, `decode`, `vocab_size`, save/load) |
| `make_corpus.py` | builds `corpus/chat.txt` from a `DIRECT` table + answer pools |
| `train.py` | training loop, window sampling, `--align`, `--resume`, presets, logging, RSS reporting |
| `eval.py` | val loss, perplexity, bits/char, samples, terminal chat, `--update-config` |
| `app.py` | `ThreadingHTTPServer` on `0.0.0.0:8000`, hot-reloads the checkpoint |
| `web/index.html` | dark mobile-friendly chat UI, inline CSS/JS only, no external assets |
| `tests/test_gradients.py` | central-difference gradient checks for every op |
| `tests/test_kv_cache.py` | incremental KV-cache decode vs full forward, plus timing |

## Engineering notes

* **Autograd memory.** Gradients and op contexts of intermediate tensors are freed as
  soon as they are consumed; only true leaves (parameters) keep `.grad`. `del loss` after
  every optimiser step and `gc.collect()` every 50 steps keeps peak RSS at `PEAKRSS`.
* **KV cache.** Incremental decoding keeps per-layer K/V arrays so each new character
  costs one token of work instead of a full recompute. Measured: `KVDIFF` max logit
  difference and **`KVSPEED`× faster** on a 60-character reply.
* **Prompt budgeting.** The server builds the prompt from recent history so that
  prompt + `max_tokens` still fits inside `block_size`; otherwise the cache would be
  rebuilt every character and a reply would take seconds.

## What it can and cannot do

**Can do** — greet you, answer the ~90 questions it was trained on, tell 20 short jokes,
comfort you when you are sad or tired, do tiny memorised sums (0–9 plus 0–9), say what it
is, and say "I am too small to know that" for anything outside its world.

**Cannot do** — reason, follow multi-step instructions, answer general knowledge, do
arithmetic reliably, keep memory between sessions, or hold a genuinely novel
conversation. It has 578k parameters and knows one 180 KB file of chat lines.

Be honest about three specific limits:

1. **Arithmetic is memorised, not computed.** `what is 3+4` works because that exact
   pair was in the corpus. `what is 47+8` will produce something plausible and wrong.
2. **No memory between sessions.** Only the last few turns of the current chat are inside
   the 128-character window. Reload the page and everything is gone. Momo never learns
   from your messages.
3. **It only knows the small world in its corpus.** Anything outside the question list
   routes to the "too small to know that" answer or to something cheerfully nonsensical.

## Real transcript

Greedy decoding (`temperature 0`, `top_k 0`), copied from the trained checkpoint in this
repo:

```
TRANSCRIPT
```

## How to scale it up

In order of impact:

1. **Data before width.** 180 KB of templated chat is the real bottleneck. Ten times more
   distinct exchanges would help far more than ten times more parameters.
2. **BPE next.** A character-level model spends most of its capacity spelling words. A
   small byte-pair tokenizer (a few hundred merges, written with the same NumPy-only rule)
   buys much longer effective context.
3. **Then width/depth.** The current budget allows roughly `n_embd 96 / n_layer 5` at
   block 128, batch 6, in ~15 min per 3,500 steps. `--preset tiny` and `--preset medium`
   are already wired up; on 2 GB RAM cut the batch before growing width, and remember
   attention cost grows with `block_size`².

## Licence

MIT — see `LICENSE`.
