# Momo — a tiny chat LLM written from scratch in NumPy

A complete, working, character-level GPT chat model — hand-written autograd engine,
transformer, AdamW, tokenizer, training loop, evaluation and a browser chat UI — with
**no deep learning framework at all**. NumPy is the only dependency. The weights were
trained from random initialisation on a 2-core / 2 GB cloud sandbox and are committed to
this repository (~2 MB).

```
  corpus/chat.txt                char tokenizer              tensors (B,T) + targets
  3,075 exchanges of              68 characters              next-character prediction
  "User: …" / "Momo: …"          encode / decode
  190 KB                         │                            │
        │                        │                            │
        └────────►  train.py  ───┴──►  tensor.py (autograd)  ──►  model.py
                       │                 reverse-mode AD           5-layer
                       │                 on float32 NumPy         decoder GPT
                       ▼                        │                    │
             checkpoints/model.npz  ◄───────────┴────────────────────┘
                       │
                       ├──►  eval.py   val loss · perplexity · bits/char · terminal REPL
                       └──►  app.py    stdlib HTTP server  ──►  web/index.html
                                         GET / · /api/status · POST /api/chat
```

## Model configuration

| Field | Value |
|---|---|
| Architecture | decoder-only transformer, GPT-2 style pre-LayerNorm |
| Parameters | **578,208** |
| Layers / heads | 5 / 4 (head dim 24) |
| Embedding width | 96 |
| Context (`block_size`) | 128 characters |
| Vocabulary | 68 characters, character-level |
| Weight tying | token embedding ↔ output head |
| Positions | learned absolute embeddings |
| Activation | GELU (tanh approximation) |
| Optimiser | AdamW, betas 0.9/0.95, weight decay 0.02, grad-clip 1.0 |
| Schedule | linear warmup (120 steps) + cosine decay to 10 % of base LR |
| Corpus | 3,075 unique exchanges, 190 KB, 187 k training characters |
| Peak RSS during training | **385 MB** (2 cores, no GPU) |

## Two-stage training (real numbers from this repo's run)

| Stage | Objective | Steps | Batch × block | LR | Train loss | Val loss (aligned) | Val loss (random windows) | Time |
|---|---|---|---|---|---|---|---|---|
| 1 — pretrain | random windows over the corpus | 3,500 | 6 × 128 | 6e-3 | ~0.25 | **0.2868** | 0.3039 | 18.7 min |
| 2 — align (`--align`) | every window starts exactly at a `User:` boundary | 2,200 | 6 × 128 | 2e-3 | ~0.15 | **0.2756** | 0.3344 | 12.1 min |

Two val numbers are reported because they measure different things and both are real:

* **random windows** — standard next-character loss on held-out exchanges, windows
  starting anywhere. This is the conservative number.
* **aligned** — windows that begin exactly at a `User:` boundary, i.e. the prompt shape
  the model actually sees when you type into the chat UI. Stage 2 is trained on aligned
  windows, so its aligned number is lower; stage 1's random number is the fairer one.

`checkpoints/config.json` stores `val_loss: 0.2756` (aligned) plus
`val_loss_random: 0.3344`, so neither number is hidden.

### Why stage 2 exists

In stage 1 a window can begin mid-exchange, so the model is happy continuing whatever
sentence it is handed — it learns to write chat lines, not to *answer* the last user
message. `--align` samples only windows that start at `User:`, so the text that follows
`Momo:` is always the reply to the line immediately before it. After alignment the model
stops echoing the previous exchange and starts answering the new one. Both flags are
general (`--align` alone works at any size), nothing is hardcoded to this run.

### Real log excerpts (`checkpoints/run_stage{1,2}.log`)

```
stage 1 | params 578,208 | layers 5 embd 96 heads 4 block 128
step     0/3500 | loss 4.2807 | lr 5.00e-05 | gnorm   3.85 |    3100 tok/s |   248 ms | rss 141MB
  eval @ 250: val_loss 1.8716 | val_align 1.7777 | ppl 6.50 | bits/char 2.700
  eval @ 1750: val_loss 0.5659 | val_align 0.5219 | ppl 1.76 | bits/char 0.816
  eval @ 3499: val_loss 0.3039 | val_align 0.2868 | ppl 1.36 | bits/char 0.438
done: 3500 steps in 18.7 min | final val_loss 0.2868 (aligned) / 0.3039 (random) | peak RSS 385 MB

stage 2 (align) | params 578,208 | layers 5 embd 96 heads 4 block 128
  eval @ 500: val_loss 0.3657 | val_align 0.3237 | ppl 1.44 | bits/char 0.528
  eval @ 1000: val_loss 0.3440 | val_align 0.2957 | ppl 1.41 | bits/char 0.496
  eval @ 2199: val_loss 0.3344 | val_align 0.2756 | ppl 1.40 | bits/char 0.482
done: 2200 steps in 12.1 min | final val_loss 0.2756 (aligned) / 0.3344 (random) | peak RSS 384 MB
```

## Quick start

```bash
python3 -m pip install numpy          # the only dependency
python3 tests/test_gradients.py       # 25 numerical gradient checks
python3 tests/test_kv_cache.py        # KV cache == autograd logits + speedup
python3 app.py                        # http://localhost:8000
python3 eval.py --check               # val loss + acceptance transcript
python3 eval.py --chat                # terminal REPL
python3 tests/check_answers.py        # grade every question in the corpus table
```

Retrain from scratch (~31 minutes on 2 slow cores):

```bash
python3 make_corpus.py
python3 train.py --steps 3500 --layers 5 --embd 96 --heads 4 --block 128 --batch 6
python3 train.py --resume --align --lr 2e-3 --steps 2200
```

`--preset nano|tiny|small|medium` sets layers/embd/heads/block/batch together
(`small` is the shape used here). `--resume` continues from `checkpoints/model.npz`;
`checkpoints/model.npz.best.npz` keeps the best-val weights seen during a run.

## Verification numbers (from `tests/`)

| Check | Result |
|---|---|
| Numerical gradient checks, all 25 ops | pass, worst relative error ≈ 5.6e-4 (float32 noise) |
| KV-cache logits vs autograd logits | max abs difference **7.0e-6** (threshold 1e-4) |
| Greedy tokens, KV cache vs full recompute | identical |
| Speed, 60-character reply | 84 ms cached vs 910 ms recompute → **10.8×** |
| Chat API latency | 50–120 ms per reply (`curl` against `app.py`) |
| Peak training RSS | **385 MB** (budget 700 MB) |
| Framework imports | none — `grep -rn "import torch\|tensorflow\|jax\|transformers" .` is empty |

## Files

| File | What it is |
|---|---|
| `tensor.py` | reverse-mode autograd over float32 NumPy: broadcasting-aware reductions, batched matmul, scatter-add, fused softmax / layer-norm / GELU / cross-entropy |
| `model.py` | the transformer, sampling (temperature, top-k, repetition penalty, stop strings) and `generate_fast` — incremental decode with a per-layer KV cache |
| `optim.py` | AdamW with decoupled weight decay, global-norm clipping, warmup + cosine LR |
| `tokenizer.py` | character tokenizer (`encode`, `decode`, `vocab_size`, save/load) |
| `make_corpus.py` | builds `corpus/chat.txt` from a `DIRECT` table plus shared answer families |
| `train.py` | training loop, window sampling, `--align`, `--resume`, presets, logging, RSS reporting |
| `eval.py` | val loss, perplexity, bits/char, samples, `--chat`, `--update-config`, `--check` |
| `app.py` | `ThreadingHTTPServer` on `0.0.0.0:8000`, hot-reloads the checkpoint on file change |
| `web/index.html` | dark mobile-friendly chat UI, inline CSS/JS/SVG only, no external assets |
| `tests/test_gradients.py` | central-difference gradient checks for every op |
| `tests/test_kv_cache.py` | incremental KV-cache decode vs the autograd forward, plus timing |
| `tests/check_answers.py` | diagnostic: asks every question in the corpus table and grades the reply |

## Engineering notes

* **Autograd memory.** A tensor's `.grad` and its saved op context are dropped as soon as
  the node has been consumed in the backward pass; only true leaves (parameters) keep
  gradients. Together with `del loss` after each step and `gc.collect()` every 50 steps,
  that keeps peak RSS at 385 MB for a 578 k-parameter model at batch 6 × block 128.
* **KV cache.** `generate_fast` keeps per-layer K/V arrays, so each new character costs
  one token of work instead of a full recompute — 10.8× faster on a 60-character reply,
  and the logits still match the autograd forward to 7e-6.
* **Prompt budgeting.** `app.py` caps the history it prepends at 64 characters and then
  spends whatever context is left on the reply, so `prompt + reply` always fits inside
  `block_size` (128). If the prompt overflowed,
  the KV cache would be rebuilt every character and replies would take seconds.
* **Corpus design.** Questions that must be answered exactly live in a `DIRECT` table and
  are never paired with random pool answers. Near-identical questions ("how are you",
  "how are you today", …) share one answer pool, so the model cannot learn two different
  endings for almost the same prompt. Answers are one short sentence, capped at ~110
  characters.
* **Validation split.** A contiguous tail split is wrong for this corpus (the file is
  generated intent by intent, so the tail has a different distribution). `load_corpus`
  holds out ~4 % of the exchanges at random instead, seeded and reproducible.

## What it can and cannot do

**Can do** — greet you, answer the ~135 questions from its corpus table, tell 20 short
jokes, comfort you when you are sad or tired, run tiny memorised sums, describe itself,
and say "I am too small to know that" for things outside its world. Greedy decoding gets
120/135 corpus questions right (`tests/check_answers.py`); with the UI defaults
(temperature 0.45, top-k 8) the wording varies but the topic stays right.

**Cannot do** — reason, follow multi-step instructions, answer general knowledge, keep
memory between sessions, or hold a genuinely novel conversation. It has 578 k parameters
and knows one 190 KB file of chat lines.

Three limits worth stating plainly:

1. **Arithmetic is memorised, not computed.** Small sums were in the training data, and
   it still slips: `what is 3+4` → "That is 3." It has no algorithm for addition, so any
   sum outside the corpus comes out plausible and wrong.
2. **No memory between sessions.** Only the last few turns of the current chat fit in the
   128-character window. Reload the page and everything is gone. Momo never learns from
   your messages.
3. **It only knows the small world in its corpus.** Questions outside the table route to
   the "too small to know that" answer or to something cheerfully nonsensical — see
   `what is the moon` below.

## Real transcript

Greedy decoding (`temperature 0`, `top_k 0`) from the checkpoint committed here, copied
verbatim — including two failures, because that is what the model actually prints:

```
User: hello
Momo: Hello! Good to see you.

User: who are you
Momo: I am Momo, a tiny chat model written with NumPy only.

User: what is your name
Momo: I am called Momo.

User: how are you
Momo: I am fine and ready to help.

User: tell me a joke
Momo: Why did the coffee file a police report? It got mugged.

User: i am sad
Momo: I am here to chat if it helps at all.

User: what is the sun
Momo: The sun is a big star that gives us light and heat.

User: do you sleep
Momo: No, I never sleep. I just wait for your next message.

User: thanks
Momo: No problem at all.

User: bye
Momo: Goodbye! Come back soon.

User: what can you do
Momo: I can chat, tell jokes and keep you company.

User: do you dream
Momo: I do not dream, but I do imagine the next character.

User: what is a cat
Momo: A cat is a four legged pet that likes to nap.

User: i am tired
Momo: I am here to chat if it helps at all.

User: do you remember me
Momo: I forget everything when a chat ends.

User: what is your favorite color
Momo: I like green, since it looks like code running well.

User: good morning
Momo: Good morning! I hope your day is bright.

User: are you human
Momo: No, I am Momo the model, not a person.

User: what is the moon          <-- failure: unrelated fact, no such answer in the corpus
Momo: The suma is the whe bache wsall ive of wells replease.

User: what is 3+4              <-- failure: arithmetic is memorised, and it slipped
Momo: That is 3.
```

Other known misses at greedy decoding: `i am bored` (answers as if you felt good),
`yes` (sometimes answers with a goodbye), `congratulations` (garbles the ending).

## How to scale it up

In order of impact:

1. **Data before width.** 190 KB of templated chat is the real bottleneck. Ten times more
   distinct exchanges, with more answer variety per question, would help far more than ten
   times more parameters.
2. **BPE next.** A character-level model spends most of its capacity spelling words. A
   small byte-pair tokenizer (a few hundred merges, still NumPy-only) buys much longer
   effective context and faster training.
3. **Then width/depth.** The budget here allows `n_embd 96 / n_layer 5` at block 128,
   batch 6, in ~15 min per 3,500 steps. `--preset tiny` / `--preset medium` are wired up;
   on 2 GB RAM cut the batch before growing width, and remember attention cost grows with
   `block_size`².

## Licence

MIT — see `LICENSE`.
