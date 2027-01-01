"""Stdlib-only HTTP server for the Momo chat demo.

    python3 app.py            # http://localhost:8000
    python3 app.py --port 8000 --host 0.0.0.0

GET  /            -> web/index.html
GET  /api/status  -> {params, config, steps, val_loss, ...}
POST /api/chat    -> {message, history, temperature, top_k, max_tokens}
                     -> {reply, ms, tokens_generated}
"""
import argparse, json, os, threading, time, gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "checkpoints")
WEB = os.path.join(HERE, "web")

DEFAULT_TEMPERATURE = 0.45
DEFAULT_TOP_K = 8
DEFAULT_MAX_TOKENS = 76


def sanitize(text: str, stop_strings=("User:", "Momo:")) -> str:
    """Keep one clean sentence: cut at newline / speaker tag, strip, add punctuation."""
    t = text.replace("\r", " ")
    for nl in ("\n", "\r"):
        if nl in t:
            t = t.split(nl)[0]
    for s in stop_strings:
        if s in t:
            t = t.split(s)[0]
    t = " ".join(t.split()).strip()
    t = t.strip(" -:;,")
    if not t:
        return "I am not sure what to say to that."
    if t[-1] not in ".!?":
        t += "."
    # collapse doubled punctuation produced by generation
    while t.endswith("..") or t.endswith("!!") or t.endswith("??"):
        t = t[:-1]
    return t


class Engine:
    """Owns the model, hot-reloads the checkpoint when files change."""

    def __init__(self, ckpt_dir=CKPT):
        self.ckpt_dir = ckpt_dir
        self.lock = threading.Lock()
        self.model = None
        self.tok = None
        self.meta = {}
        self._mtime = (0, 0)
        self.reload(force=True)

    def _mtimes(self):
        m = os.path.join(self.ckpt_dir, "model.npz")
        c = os.path.join(self.ckpt_dir, "config.json")
        return (os.path.getmtime(m) if os.path.exists(m) else 0,
                os.path.getmtime(c) if os.path.exists(c) else 0)

    def reload(self, force=False):
        mt = self._mtimes()
        if not force and mt == self._mtime and self.model is not None:
            return False
        cfg_path = os.path.join(self.ckpt_dir, "config.json")
        tok_path = os.path.join(self.ckpt_dir, "tokenizer.json")
        model_path = os.path.join(self.ckpt_dir, "model.npz")
        if not (os.path.exists(cfg_path) and os.path.exists(model_path) and os.path.exists(tok_path)):
            raise SystemExit("missing checkpoint files in checkpoints/ - run train.py first")
        cfg = GPTConfig.from_dict(json.load(open(cfg_path)))
        cfg.block_size = min(cfg.block_size, 256)
        tok = CharTokenizer.load(tok_path)
        model = GPT(cfg)
        model.load(model_path)
        meta = json.load(open(cfg_path))
        gc.collect()
        self.model, self.tok, self.meta, self._mtime = model, tok, meta, mt
        print(f"[engine] loaded checkpoint: {model.count_params():,} params, "
              f"steps={meta.get('steps')}, val_loss={meta.get('val_loss')}", flush=True)
        return True

    def status(self):
        with self.lock:
            changed = self.reload()
        m = self.model
        return {
            "name": "Momo",
            "params": m.count_params(),
            "config": margin_config(m),
            "steps": self.meta.get("steps", 0),
            "val_loss": self.meta.get("val_loss"),
            "stage": self.meta.get("stage", 1),
            "temperature": DEFAULT_TEMPERATURE,
            "top_k": DEFAULT_TOP_K,
        }

    # ---------------- prompt building ----------------
    HISTORY_BUDGET = 64   # characters of past turns we are willing to spend

    def build_prompt(self, message, history):
        """Recent history + the new user line.

        The history gets at most HISTORY_BUDGET characters (roughly one exchange) so a
        reply always has room inside block_size; the caller then caps generation at
        whatever is left, which keeps the KV cache valid for the whole reply.
        """
        block = self.model.config.block_size
        msg = " ".join(str(message).split())[:180]
        used = len(msg) + len("User: \nMomo:") + 2
        turns = []
        items = list(history or [])
        # defensive: a caller that appends the new message to history would otherwise
        # duplicate the user line in the prompt
        while items:
            last = items[-1]
            last_content = " ".join(str(last.get("content", "")).split())
            if last.get("role") == "user" and last_content == msg:
                items.pop()
            else:
                break
        for item in reversed(items):
            role = item.get("role")
            content = " ".join(str(item.get("content", "")).split())[:160]
            if role not in ("user", "momo") or not content:
                continue
            piece = f"User: {content}\n" if role == "user" else f"Momo: {content}\n\n"
            if used + len(piece) > min(self.HISTORY_BUDGET, block - 24):
                break
            turns.append(piece)
            used += len(piece)
        prompt = "".join(reversed(turns))
        if prompt:
            prompt += "\n\n"
        return prompt + f"User: {msg}\nMomo:"

    def chat(self, message, history=None, temperature=DEFAULT_TEMPERATURE,
             top_k=DEFAULT_TOP_K, max_tokens=DEFAULT_MAX_TOKENS):
        with self.lock:
            self.reload()
            model, tok = self.model, self.tok
            max_tokens = int(max(4, min(int(max_tokens), 120)))
            temperature = float(max(0.0, min(float(temperature), 1.5)))
            top_k = int(max(0, min(int(top_k), 100)))
            prompt = self.build_prompt(message, history)
            ids = tok.encode(prompt)
            block = model.config.block_size
            if len(ids) > block - 8:            # pathological prompt: keep the newest end
                ids = ids[-(block - 8):]
            # spend whatever context is left on the reply instead of dropping history
            max_tokens = max(8, min(max_tokens, block - len(ids) - 1))
            t0 = time.time()
            gen = model.generate_fast(ids, max_tokens, tok,
                                      temperature=temperature, top_k=top_k,
                                      repetition_penalty=1.12,
                                      stop_strings=("User:", "\n"),
                                      rng=np.random.default_rng())
            ms = (time.time() - t0) * 1000.0
            raw = tok.decode(gen)
            reply = sanitize(raw)
            return {"reply": reply, "ms": round(ms, 1), "tokens_generated": len(gen),
                    "prompt_chars": len(prompt)}


def margin_config(model):
    c = model.config
    return {"vocab_size": c.vocab_size, "block_size": c.block_size,
            "n_layer": c.n_layer, "n_head": c.n_head, "n_embd": c.n_embd}


ENGINE = None


class Handler(BaseHTTPRequestHandler):
    server_version = "MomoHTTP/1.0"

    def log_message(self, fmt, *args):
        pass  # quiet

    def _send(self, code, body, ctype="application/json", extra=None):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, code, obj):
        self._send(code, json.dumps(obj), "application/json")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            try:
                html = open(os.path.join(WEB, "index.html"), encoding="utf-8").read()
            except FileNotFoundError:
                return self._json(500, {"error": "web/index.html missing"})
            return self._send(200, html, "text/html")
        if path == "/api/status":
            try:
                return self._json(200, ENGINE.status())
            except Exception as e:
                return self._json(500, {"error": str(e)})
        if path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        if path != "/api/chat":
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            payload = json.loads(raw.decode("utf-8") or "{}")
        except Exception as e:
            return self._json(400, {"error": f"bad json: {e}"})
        message = payload.get("message", "")
        if not isinstance(message, str) or not message.strip():
            return self._json(400, {"error": "message required"})
        try:
            out = ENGINE.chat(
                message.strip(),
                history=payload.get("history") or [],
                temperature=payload.get("temperature", DEFAULT_TEMPERATURE),
                top_k=payload.get("top_k", DEFAULT_TOP_K),
                max_tokens=payload.get("max_tokens", DEFAULT_MAX_TOKENS),
            )
        except Exception as e:
            import traceback; traceback.print_exc()
            return self._json(500, {"error": str(e)})
        self._json(200, out)


def main():
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args()
    ENGINE = Engine()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"Momo chat server on http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
