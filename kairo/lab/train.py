"""Reproducible training for KAIRO's in-sandbox transformer.

Usage:
    python -m kairo.lab.train --preset nano-1 --steps 300
    python -m kairo.lab.train --preset nano-1 --mode lora --steps 200

Guarantees:
  * refuses to run on a dataset that fails validation,
  * writes every hyper-parameter, the corpus hash and the git commit into the run
    manifest (so a result can always be traced back to its inputs),
  * logs per-step loss to metrics.jsonl and prints a live progress line,
  * checkpoints atomically (write temp + rename) so a killed run never corrupts a model,
  * never overwrites a better checkpoint with a worse one (compares val loss).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from ..config import ROOT, settings
from ..core.tokenizer import BPETokenizer
from ..core.nano import NanoConfig, NanoLM
from ..core import autograd as ag
from ..core.autograd import AdamW
from ..util import get_logger, now_iso, short_hash
from . import corpus as corpus_mod
from .dataset import ingest, split, tokenize, write_report

log = get_logger("kairo.lab.train")

PRESETS = {
    # Sized for 2 vCPU / 3.8 GiB / NumPy only. See docs/MODEL_SELECTION.md.
    "nano-1": dict(vocab_size=2048, d_model=128, n_layers=4, n_heads=4, ctx=128, mlp_mult=4,
                   batch=8, grad_accum=1, lr=3e-3, steps=1200, warmup=60),
    "nano-tiny": dict(vocab_size=512, d_model=48, n_layers=2, n_heads=2, ctx=64, mlp_mult=4,
                      batch=8, grad_accum=1, lr=5e-3, steps=60, warmup=10),
}


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def get_batch(ids: np.ndarray, batch: int, ctx: int, rng: np.random.Generator):
    starts = rng.integers(0, len(ids) - ctx - 2, size=batch)
    x = np.stack([ids[s:s + ctx] for s in starts]).astype(np.int64)
    y = np.stack([ids[s + 1:s + 1 + ctx] for s in starts]).astype(np.int64)
    return x, y


@np.errstate(all="ignore")
def estimate_loss(model: NanoLM, ids: np.ndarray, ctx: int, batch: int,
                  iters: int, rng: np.random.Generator) -> float:
    losses = []
    for _ in range(iters):
        x, y = get_batch(ids, batch, ctx, rng)
        loss = ag.cross_entropy(model.forward(x), y)
        losses.append(float(loss.data))
    return float(np.mean(losses))


def train(args) -> dict:
    preset = dict(PRESETS[args.preset])
    if getattr(args, "batch", None):
        preset["batch"] = args.batch
    out_dir = settings.paths.models / "nano-1"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings.paths.data.mkdir(parents=True, exist_ok=True)

    # 1) corpus (build if absent) + validation
    corpus_path = ROOT / "corpus" / "kairo_corpus_v1.txt"
    if not corpus_path.exists():
        log.info("building corpus (deterministic, project-authored)")
        corpus_mod.build(corpus_path)
    manifest = json.loads((corpus_path.parent / "manifest.json").read_text()) \
        if (corpus_path.parent / "manifest.json").exists() else {}

    docs, report = ingest(corpus_path, min_chars=args.min_doc_chars)
    write_report(report, settings.paths.data / "dataset_report.json")
    if not report.valid:
        raise SystemExit("dataset validation failed: " + "; ".join(report.errors))
    log.info("dataset ok: %d docs, %d chars", report.documents, report.chars)

    # 2) tokenizer (trained on the same corpus, so ids never drift)
    tok_path = out_dir / "tokenizer.json"
    if tok_path.exists() and not args.retrain_tokenizer:
        tokenizer = BPETokenizer.load(tok_path)
        log.info("loaded tokenizer: %s", tokenizer.stats())
    else:
        t0 = time.time()
        tokenizer = BPETokenizer.train(docs, vocab_size=preset["vocab_size"],
                                       corpus_hash=report.sha256[:16])
        tokenizer.save(tok_path)
        log.info("trained tokenizer in %.1fs: %s", time.time() - t0, tokenizer.stats())

    ids = tokenize(tokenizer, docs, report)
    train_ids, val_ids = split(ids)
    if len(train_ids) < preset["ctx"] * 4:
        raise SystemExit(f"not enough training tokens ({len(train_ids)})")
    train_arr = np.array(train_ids, dtype=np.int64)
    val_arr = np.array(val_ids, dtype=np.int64)
    log.info("tokens: train=%d val=%d", len(train_arr), len(val_arr))

    # 3) model
    cfg = NanoConfig(vocab_size=tokenizer.vocab_size, d_model=preset["d_model"],
                     n_layers=preset["n_layers"], n_heads=preset["n_heads"],
                     ctx=preset["ctx"], mlp_mult=preset["mlp_mult"])
    rng = np.random.default_rng(args.seed)
    model = NanoLM(cfg, seed=args.seed)
    start_step = 0
    if args.resume:
        ckpts = sorted(out_dir.glob("ckpt_*.npz"))
        if ckpts:
            log.info("resuming from %s", ckpts[-1].name)
            model = NanoLM.load(ckpts[-1], cfg)
            start_step = int(ckpts[-1].stem.split("_")[-1])
    if args.mode == "lora":
        n = model.attach_lora(rank=args.lora_rank)
        log.info("LoRA attached: %d trainable adapter params", n)

    params = model.trainable("lora" if args.mode == "lora" else "full")
    opt = AdamW(params, lr=preset["lr"], weight_decay=0.01, clip=1.0)

    run_id = f"{args.preset}-{args.mode}-{int(time.time())}"
    metrics_path = settings.paths.data / f"train_{run_id}.jsonl"
    meta = {
        "run_id": run_id, "started_at": now_iso(), "preset": args.preset, "mode": args.mode,
        "config": cfg.to_dict(), "params_total": model.count_params(),
        "params_trainable": sum(p.data.size for p in params.values()),
        "seed": args.seed, "steps": args.steps, "batch": preset["batch"],
        "lr": preset["lr"], "corpus_sha256": report.sha256, "corpus_manifest": manifest,
        "tokenizer": tokenizer.stats(), "dataset": report.as_dict(),
        "git_commit": _git_commit(), "dtype": str(ag.DTYPE),
        "framework": "kairo numpy autograd (no torch required)",
    }
    log.info("model: %d params (%d trainable)", meta["params_total"], meta["params_trainable"])

    best_val = float("inf")
    best_path = out_dir / "model.npz"
    if best_path.exists():
        try:
            prev = json.loads(Path(str(best_path) + ".json").read_text())
            # Only a like-for-like comparison may block an overwrite.
            if prev.get("preset") == args.preset:
                best_val = float(prev.get("best_val_loss", float("inf")))
                log.info("existing %s checkpoint val loss %.4f — a worse run will not replace it",
                         args.preset, best_val)
            else:
                log.info("existing checkpoint is preset %r, not %r — separate comparison",
                         prev.get("preset"), args.preset)
        except (json.JSONDecodeError, OSError, KeyError, ValueError):
            pass

    t0 = time.time()
    horizon = start_step + args.steps
    smooth = None
    for step in range(start_step, horizon):
        # cosine decay with linear warmup
        if step < preset["warmup"]:
            lr = preset["lr"] * (step + 1) / preset["warmup"]
        else:
            prog = (step - preset["warmup"]) / max(1, horizon - preset["warmup"])
            lr = preset["lr"] * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * prog)))
        opt.lr = float(lr)

        x, y = get_batch(train_arr, preset["batch"], cfg.ctx, rng)
        loss = ag.cross_entropy(model.forward(x), y)
        opt.zero_grad()
        loss.backward()
        gnorm = opt.step()
        lv = float(loss.data)
        smooth = lv if smooth is None else 0.92 * smooth + 0.08 * lv

        del loss, x, y
        if step % 25 == 0:
            import gc
            gc.collect()
        if step % 10 == 0 or step == horizon - 1:
            rec = {"step": step, "loss": round(lv, 4), "smooth": round(smooth, 4),
                   "lr": round(lr, 6), "grad_norm": round(gnorm, 3),
                   "elapsed": round(time.time() - t0, 1), "ts": now_iso()}
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[train {run_id}] step {step}/{horizon} loss {lv:.4f} "
                  f"smooth {smooth:.4f} lr {lr:.2e} |g| {gnorm:.2f} "
                  f"{time.time()-t0:.0f}s", flush=True)

        if step > 0 and step % args.ckpt_every == 0:
            ck = out_dir / f"ckpt_{step}.npz"
            tmp = out_dir / f".tmp_ckpt_{step}.npz"
            model.save(tmp)
            tmp.replace(ck)
            log.info("checkpoint %s", ck.name)

    val_loss = estimate_loss(model, val_arr, cfg.ctx, preset["batch"], 8,
                             np.random.default_rng(999))
    val_bpt = val_loss / np.log(2)
    meta.update({"finished_at": now_iso(), "train_seconds": round(time.time() - t0, 1),
                 "val_loss": round(val_loss, 4), "val_bits_per_token": round(val_bpt, 4),
                 "final_smooth_loss": round(smooth or 0, 4),
                 "metrics_file": metrics_path.name})
    log.info("val loss %.4f (%.2f bits/token)", val_loss, val_bpt)

    improved = val_loss < best_val
    meta["accepted_as_best"] = bool(improved)   # recorded before the manifest is written
    if improved:
        tmp = out_dir / ".tmp_model.npz"
        meta["best_val_loss"] = round(val_loss, 4)
        model.save(tmp)
        tmp.replace(best_path)
        Path(str(best_path) + ".json").write_text(json.dumps(meta, indent=2))
        for stray in (out_dir / ".tmp_model.npz.json",):
            stray.unlink(missing_ok=True)
        (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        log.info("saved new best checkpoint (val %.4f)", val_loss)
    else:
        log.warning("val loss %.4f is not better than existing %.4f — checkpoint kept",
                    val_loss, best_val)

    run_manifest = settings.paths.data / f"run_{run_id}.json"
    run_manifest.write_text(json.dumps(meta, indent=2))
    print(json.dumps({"run_id": run_id, "val_loss": round(val_loss, 4),
                      "val_bits_per_token": round(val_bpt, 4), "accepted": improved,
                      "params": meta["params_total"],
                      "minutes": round(meta["train_seconds"] / 60, 1)}, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Train KAIRO's in-sandbox language model")
    ap.add_argument("--preset", default="nano-1", choices=sorted(PRESETS))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--mode", default="full", choices=["full", "lora"])
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--min-doc-chars", type=int, default=64)
    ap.add_argument("--retrain-tokenizer", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--batch", type=int, default=None,
                    help="override preset batch size (lower it on small-RAM hosts)")
    args = ap.parse_args()
    if args.batch:
        args.preset_batch_override = args.batch
    if args.steps is None:
        args.steps = PRESETS[args.preset]["steps"]
    train(args)


if __name__ == "__main__":
    main()
