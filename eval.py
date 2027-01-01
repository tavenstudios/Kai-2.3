"""Evaluate the trained Momo checkpoint.

    python3 eval.py                 # val loss / perplexity / bits-per-char + samples
    python3 eval.py --chat          # terminal REPL
    python3 eval.py --update-config # write val_loss + steps into checkpoints/config.json
    python3 eval.py --check         # run the acceptance questions with greedy decoding
"""
import argparse, json, os, sys, time
import numpy as np

from model import GPT, GPTConfig
from tokenizer import CharTokenizer
from train import load_corpus, eval_loss, eval_loss_aligned
from app import sanitize

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "checkpoints")

ACCEPTANCE = [
    "hello", "who are you", "what is your name", "how are you", "tell me a joke",
    "i am sad", "what is the sun", "do you sleep", "thanks", "bye",
]


def load_model(ckpt=CKPT):
    cfg = GPTConfig.from_dict(json.load(open(os.path.join(ckpt, "config.json"))))
    tok = CharTokenizer.load(os.path.join(ckpt, "tokenizer.json"))
    model = GPT(cfg)
    model.load(os.path.join(ckpt, "model.npz"))
    meta = json.load(open(os.path.join(ckpt, "config.json")))
    return model, tok, meta


def reply(model, tok, message, history=None, temperature=0.0, top_k=0, max_new=90,
          repetition_penalty=1.12):
    """Same prompt policy the web app uses: recent history + 'User: msg\\nMomo:'."""
    block = model.config.block_size
    tail = f"User: {message.strip()}\nMomo:"
    used = len(tail) + 2
    pieces = []
    for role, content in reversed(history or []):
        piece = f"User: {content}\n" if role == "user" else f"Momo: {content}\n\n"
        if used + len(piece) > min(64, block - 24):
            break
        pieces.append(piece)
        used += len(piece)
    prompt = ("".join(reversed(pieces)) + "\n\n" + tail) if pieces else tail
    ids = tok.encode(prompt)
    if len(ids) > block - 8:
        ids = ids[-(block - 8):]
    max_new = max(8, min(max_new, block - len(ids) - 1))
    gen = model.generate_fast(ids, max_new, tok, temperature=temperature, top_k=top_k,
                              repetition_penalty=repetition_penalty,
                              stop_strings=("User:", "\n"))
    return sanitize(tok.decode(gen))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--update-config", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=0)
    args = ap.parse_args()

    model, tok, meta = load_model()
    if not args.chat:
        _, _, val_ids, _, val_text = load_corpus()
        t0 = time.time()
        v = eval_loss(model, val_ids, model.config.block_size, batch=6)
        va = eval_loss_aligned(model, tok, val_text, model.config.block_size, batch=6)
        print(f"checkpoint : {CKPT}/model.npz  ({model.count_params():,} params)")
        print(f"config     : {model.config.to_dict()}")
        print(f"val loss   : {v:.4f}   (random windows over held-out exchanges)")
        print(f"val align  : {va:.4f}   (windows starting at a 'User:' boundary - how the "
              f"model is actually prompted)")
        print(f"perplexity : {np.exp(va):.2f}   (from val align)")
        print(f"bits/char  : {va/np.log(2):.3f}")
        print(f"eval time  : {time.time()-t0:.1f}s over 20 windows of "
              f"{model.config.block_size} tokens")
        print()
        prompts = ACCEPTANCE[:args.samples] if args.check else \
            ["hello", "tell me a joke", "who are you", "i am sad", "what is the sun"]
        print("samples:")
        for p in prompts:
            print(f"  User: {p}\n  Momo: {reply(model, tok, p, temperature=args.temperature, top_k=args.top_k)}")
        if args.update_config:
            cfg_path = os.path.join(CKPT, "config.json")
            data = json.load(open(cfg_path))
            data["val_loss"] = round(float(va), 4)
            data["val_loss_random"] = round(float(v), 4)
            data["steps"] = meta.get("steps", data.get("steps"))
            json.dump(data, open(cfg_path, "w"), indent=2)
            print(f"\nupdated {cfg_path}: val_loss={data['val_loss']} "
                  f"(random-window {data['val_loss_random']}) steps={data['steps']}")
    if args.check:
        print("\n" + "=" * 60)
        print("greedy acceptance transcript (temperature 0, top_k 0)")
        print("=" * 60)
        for p in ACCEPTANCE:
            print(f"User: {p}")
            print(f"Momo: {reply(model, tok, p)}")
            print()
    if args.chat:
        hist = []
        print("Momo terminal chat. Empty line to quit. (temperature 0.45, top-k 8)")
        while True:
            try:
                line = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                break
            t0 = time.time()
            r = reply(model, tok, line, hist, temperature=0.45, top_k=8)
            ms = (time.time() - t0) * 1000
            print(f"Momo: {r}   [{ms:.0f} ms]")
            hist.append(("user", line))
            hist.append(("momo", r))
            hist = hist[-6:]


if __name__ == "__main__":
    main()
