"""Train Momo: a tiny character-level GPT on the chat corpus. NumPy only.

    python3 train.py --steps 3500 --layers 5 --embd 96 --heads 4 --block 128 --batch 6
    python3 train.py --resume --align --lr 2e-3 --steps 2200

Stage 1 (pretrain) samples random windows from the corpus.  Stage 2 (--align)
only samples windows that begin exactly at a "User:" boundary, which teaches the
model to answer the *last* user line instead of echoing the previous sentence.
"""
import argparse, gc, json, os, random, resource, sys, time
import numpy as np

from model import GPT, GPTConfig
from optim import AdamW, get_lr
from tokenizer import CharTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "checkpoints")
CORPUS = os.path.join(HERE, "corpus", "chat.txt")

PRESETS = {  # name: (layers, embd, heads, block, batch)
    "nano":   (3, 64, 4, 64, 8),
    "tiny":   (4, 96, 4, 96, 8),
    "small":  (5, 96, 4, 128, 6),   # default: fits 2 cores / 2 GB
    "medium": (6, 192, 6, 128, 4),
}


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def split_corpus(text, val_frac=0.04, seed=99):
    """Split by exchange: hold out ~val_frac of the "User:/Momo:" blocks at random.

    A contiguous tail split is wrong here - the corpus is generated intent by intent,
    so the tail is a different distribution from the head.  A seeded random holdout
    keeps train and val distribution-matched.
    """
    blocks = [b for b in text.split("\n\n") if b.strip()]
    rng = random.Random(seed)
    idx = list(range(len(blocks)))
    rng.shuffle(idx)
    n_val = max(20, int(len(blocks) * val_frac))
    val_idx = set(idx[:n_val])
    train_blocks = [b for i, b in enumerate(blocks) if i not in val_idx]
    val_blocks = [b for i, b in enumerate(blocks) if i in val_idx]
    train_text = "\n\n".join(train_blocks) + "\n\n"
    val_text = "\n\n".join(val_blocks) + "\n\n"
    return train_text, val_text


def load_corpus(val_frac=0.04, seed=99):
    text = open(CORPUS, encoding="utf-8").read()
    train_text, val_text = split_corpus(text, val_frac, seed)
    tok = CharTokenizer.from_text(text)
    train_ids = np.array(tok.encode(train_text), dtype=np.int64)
    val_ids = np.array(tok.encode(val_text), dtype=np.int64)
    return tok, train_ids, val_ids, train_text, val_text


class WindowSampler:
    """Sample (x, y) windows. If aligned, every window starts at 'User:'."""

    def __init__(self, ids, block, batch, aligned_starts=None, rng=None):
        self.ids = ids
        self.block = block
        self.batch = batch
        self.starts = aligned_starts
        self.rng = rng or np.random.default_rng(0)

    def get(self):
        B, T = self.batch, self.block
        x = np.zeros((B, T), dtype=np.int64)
        y = np.zeros((B, T), dtype=np.int64)
        n = len(self.ids)
        for i in range(B):
            if self.starts is not None and len(self.starts):
                # aligned: start exactly at a prompt boundary in the *train* range
                s = int(self.starts[self.rng.integers(0, len(self.starts))])
                start = min(s, max(0, n - T - 1))
            else:
                start = int(self.rng.integers(0, max(1, n - T - 1)))
            end = start + T
            x[i] = self.ids[start:end]
            y[i] = self.ids[start + 1:end + 1]
        return x, y


def eval_loss(model, val_ids, block, iters=20, batch=6, seed=123):
    rng = np.random.default_rng(seed)
    tot = 0.0
    n = len(val_ids)
    for _ in range(iters):
        x = np.zeros((batch, block), dtype=np.int64)
        y = np.zeros((batch, block), dtype=np.int64)
        for i in range(batch):
            start = int(rng.integers(0, max(1, n - block - 1)))
            x[i] = val_ids[start:start + block]
            y[i] = val_ids[start + 1:start + block + 1]
        loss = model.loss(x, y)
        tot += float(loss.data)
        del loss
    return tot / iters


def aligned_starts_for(text, tok, block):
    """Character positions in `text` where a window may start ('User:' boundaries)."""
    ids_len = len(tok.encode(text))
    return [len(tok.encode(text[:i])) for i in range(len(text))
            if text.startswith("User:", i) and 0 < len(tok.encode(text[:i])) < ids_len - block - 1]


def eval_loss_aligned(model, tok, val_text, block, iters=20, batch=6, seed=321):
    """Validation loss on windows that begin at a 'User:' boundary.

    Stage 2 is trained only on aligned windows, so this is the metric that matches how
    the model is actually prompted at chat time.  Reported next to the plain random-window
    val loss so neither number is hidden.
    """
    ids = np.array(tok.encode(val_text), dtype=np.int64)
    starts = aligned_starts_for(val_text, tok, block)
    if not starts:
        return float("nan")
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(iters):
        x = np.zeros((batch, block), dtype=np.int64)
        y = np.zeros((batch, block), dtype=np.int64)
        for i in range(batch):
            st = int(starts[rng.integers(0, len(starts))])
            x[i] = ids[st:st + block]
            y[i] = ids[st + 1:st + block + 1]
        loss = model.loss(x, y)
        tot += float(loss.data)
        del loss
    return tot / iters


def build_prompt_answered(tok, prompt):
    return tok.encode(f"User: {prompt}\nMomo:")


def sample_replies(model, tok, prompts, temperature=0.0, top_k=0, max_new=60):
    out = []
    for p in prompts:
        ids = build_prompt_answered(tok, p)
        gen = model.generate_fast(ids[-(model.config.block_size - max_new):], max_new, tok,
                                  temperature=temperature, top_k=top_k,
                                  stop_strings=("User:", "\n"))
        out.append((p, tok.decode(gen).replace("\n", " ").strip()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--embd", type=int, default=96)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--preset", type=str, default=None, choices=list(PRESETS))
    ap.add_argument("--warmup", type=int, default=120)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--align", action="store_true", help="stage 2: windows start at 'User:'")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stage", type=int, default=None, help="stage number for log/ckpt naming")
    args = ap.parse_args()

    if args.preset:
        L, E, H, B, BS = PRESETS[args.preset]
        args.layers, args.embd, args.heads, args.block, args.batch = L, E, H, B, BS
    stage = args.stage if args.stage else (2 if args.align else 1)
    os.makedirs(CKPT, exist_ok=True)
    log_path = os.path.join(CKPT, f"run_stage{stage}.log")
    log_f = open(log_path, "w")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    tok, train_ids, val_ids, train_text, val_text = load_corpus()
    model_path = os.path.join(CKPT, "model.npz")
    cfg_path = os.path.join(CKPT, "config.json")

    if args.resume and os.path.exists(model_path):
        old = json.load(open(cfg_path))
        cfg = GPTConfig.from_dict(old)
        cfg.block_size = max(cfg.block_size, args.block)
        model = GPT(cfg, seed=args.seed)
        model.load(model_path)
        log(f"resumed from {model_path} (vocab {cfg.vocab_size}, block {cfg.block_size})")
    else:
        cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block,
                        n_layer=args.layers, n_head=args.heads, n_embd=args.embd)
        model = GPT(cfg, seed=args.seed)
    assert cfg.vocab_size == tok.vocab_size, (cfg.vocab_size, tok.vocab_size)

    aligned = None
    if args.align:
        # every window must begin exactly at a prompt boundary inside the train split
        text = train_text
        starts = [len(tok.encode(text[:i])) for i in range(len(text)) if text.startswith("User:", i)]
        aligned = [s for s in starts if 0 < s < len(train_ids) - cfg.block_size - 1]
    sampler = WindowSampler(train_ids, args.block, args.batch, aligned,
                            np.random.default_rng(args.seed + stage))

    opt = AdamW(model.param_list(), lr=args.lr, weight_decay=args.wd, clip=args.clip)
    nparam = model.count_params()
    log("=" * 74)
    log(f"stage {stage}{' (align)' if args.align else ''} | params {nparam:,} | "
        f"layers {cfg.n_layer} embd {cfg.n_embd} heads {cfg.n_head} block {args.block}")
    log(f"train tokens {len(train_ids):,} | val tokens {len(val_ids):,} | "
        f"batch {args.batch} | steps {args.steps} | lr {args.lr} | vocab {cfg.vocab_size}")
    log("=" * 74)

    t_start = time.time()
    best_val = 9.9
    run_tokens = 0
    for step in range(args.steps):
        lr = get_lr(step, args.steps, args.lr, warmup=args.warmup)
        x, y = sampler.get()
        t0 = time.time()
        loss = model.loss(x, y)
        lval = float(loss.data)
        loss.backward()
        del loss
        gnorm = opt.step(lr)
        opt.zero_grad()
        run_tokens += x.size
        dt = time.time() - t0
        if step % args.log_every == 0 or step == args.steps - 1:
            elapsed = time.time() - t_start
            tok_s = run_tokens / max(1e-9, elapsed)
            log(f"step {step:5d}/{args.steps} | loss {lval:.4f} | lr {lr:.2e} | "
                f"gnorm {gnorm:6.2f} | {tok_s:7.0f} tok/s | {dt*1000:5.0f} ms | "
                f"rss {peak_rss_mb():.0f}MB")
        if step % 50 == 0 and step > 0:
            gc.collect()
        if step > 0 and (step % args.eval_every == 0 or step == args.steps - 1):
            v = eval_loss(model, val_ids, args.block, batch=args.batch)
            va = eval_loss_aligned(model, tok, val_text, args.block, batch=args.batch)
            log(f"  eval @ {step}: val_loss {v:.4f} | val_align {va:.4f} | ppl {np.exp(v):.2f} | "
                f"bits/char {v/np.log(2):.3f}")
            for p, r in sample_replies(model, tok,
                                       ["hello", "tell me a joke", "i am sad"],
                                       temperature=0.0):
                log(f"    sample  User: {p}\n            Momo: {r}")
            if v < best_val:
                best_val = v
                model.save(model_path + ".best.npz")
            model.save(model_path)
            model.save_config(cfg_path, {"val_loss": round(va, 4), "val_loss_random": round(v, 4),
                                         "steps": step + 1, "stage": stage, "params": nparam,
                                         "train_tokens": int(len(train_ids)),
                                         "peak_rss_mb": round(peak_rss_mb(), 1)})
            log(f"  saved checkpoint ({os.path.getsize(model_path)/1e6:.2f} MB)")
        if step > 0 and step % args.ckpt_every == 0:
            model.save(model_path)

    # final save + config
    v = eval_loss(model, val_ids, args.block, batch=args.batch)
    va = eval_loss_aligned(model, tok, val_text, args.block, batch=args.batch)
    model.save(model_path)
    tok.save(os.path.join(CKPT, "tokenizer.json"))
    model.save_config(cfg_path, {"val_loss": round(va, 4), "val_loss_random": round(v, 4),
                                 "steps": args.steps, "stage": stage, "params": nparam,
                                 "peak_rss_mb": round(peak_rss_mb(), 1)})
    total = time.time() - t_start
    log("-" * 74)
    log(f"done: {args.steps} steps in {total/60:.1f} min | final val_loss {va:.4f} (aligned) / "
        f"{v:.4f} (random windows) | ppl {np.exp(va):.2f} | peak RSS {peak_rss_mb():.0f} MB")
    log("-" * 74)
    log_f.close()


if __name__ == "__main__":
    main()
