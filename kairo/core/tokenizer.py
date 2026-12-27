"""Byte-level BPE tokenizer with a chat template — trained, not guessed.

Training is GPT-2 style: regex pre-tokenisation into words, BPE merges over the
*unique-word* frequency table (fast in pure Python), then a compact JSON vocab.
The tokenizer is the single source of truth for both training and inference, so
token ids can never drift between the lab and the runtime.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

PRE_TOKEN_RE = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+"""
)

SPECIALS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>", "<|system|>", "<|tool|>"]
PAD, BOS, EOS, USER, ASSISTANT, SYSTEM, TOOL = SPECIALS


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]], specials: dict[str, int], corpus_hash: str = ""):
        self.merges = [tuple(m) for m in merges]
        self.specials = specials
        self.corpus_hash = corpus_hash
        self._build()

    # ------------------------------------------------------------- building
    def _build(self) -> None:
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        nxt = 256
        for a, b in self.merges:
            self.vocab[nxt] = self.vocab[a] + self.vocab[b]
            nxt += 1
        self._special_int = dict(self.specials)
        for tok, tid in self.specials.items():
            self.vocab[tid] = tok.encode("utf-8")
        self.encoder: dict[bytes, int] = {v: k for k, v in self.vocab.items()}

    # -------------------------------------------------------------- training
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 2048, corpus_hash: str = "") -> "BPETokenizer":
        word_freq: Counter[bytes] = Counter()
        for t in texts:
            for w in PRE_TOKEN_RE.findall(t):
                word_freq[w.encode("utf-8")] += 1
        # represent each word as a tuple of ints 0..255
        words: list[list[int]] = [list(w) for w in word_freq]
        counts: list[int] = list(word_freq.values())

        merges: list[tuple[int, int]] = []
        next_id = 256
        target_merges = max(0, vocab_size - 256 - len(SPECIALS))
        for _ in range(target_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for w, c in zip(words, counts):
                for i in range(len(w) - 1):
                    pair_counts[(w[i], w[i + 1])] += c
            if not pair_counts:
                break
            (a, b), freq = pair_counts.most_common(1)[0]
            if freq < 2:
                break
            merges.append((a, b))
            new_id = next_id
            next_id += 1
            for i, w in enumerate(words):
                if len(w) < 2 or (a not in w):
                    continue
                out: list[int] = []
                j = 0
                while j < len(w):
                    if j < len(w) - 1 and w[j] == a and w[j + 1] == b:
                        out.append(new_id)
                        j += 2
                    else:
                        out.append(w[j])
                        j += 1
                words[i] = out
        specials = {tok: 256 + len(merges) + i for i, tok in enumerate(SPECIALS)}
        return cls(merges, specials, corpus_hash)

    # ------------------------------------------------------------- encoding
    def _bpe(self, token: bytes) -> list[int]:
        parts = list(token)
        while len(parts) >= 2:
            pairs = [(parts[i], parts[i + 1]) for i in range(len(parts) - 1)]
            best = min(pairs, key=lambda p: self.ranks.get(p, 1 << 30))
            if best not in self.ranks:
                break
            a, b = best
            merged = self.ranks[best] + 256
            out: list[int] = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                    out.append(merged)
                    i += 2
                else:
                    out.append(parts[i])
                    i += 1
            parts = out
        return parts

    def encode(self, text: str, allowed_special: Sequence[str] | None = None) -> list[int]:
        allowed = set(allowed_special or ())
        ids: list[int] = []
        if not allowed:
            for tok in PRE_TOKEN_RE.findall(text):
                ids.extend(self._bpe(tok.encode("utf-8")))
            return ids
        # split around specials that are explicitly permitted
        pattern = "(" + "|".join(re.escape(s) for s in allowed) + ")"
        for chunk in re.split(pattern, text):
            if not chunk:
                continue
            if chunk in allowed:
                ids.append(self._special_int[chunk])
            else:
                for tok in PRE_TOKEN_RE.findall(chunk):
                    ids.extend(self._bpe(tok.encode("utf-8")))
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        out = bytearray()
        inv_special = {v: k for k, v in self._special_int.items()}
        for i in ids:
            if i in inv_special:
                if not skip_special:
                    out.extend(inv_special[i].encode())
                continue
            b = self.vocab.get(int(i))
            if b is not None:
                out.extend(b)
        return out.decode("utf-8", errors="replace")

    # --------------------------------------------------------------- chat io
    def apply_chat(self, messages: Sequence[dict]) -> str:
        buf = [BOS]
        for m in messages:
            role = m.get("role", "user")
            tag = {"user": USER, "assistant": ASSISTANT, "system": SYSTEM, "tool": TOOL}.get(role, USER)
            buf.append(f"{tag}{m.get('content','')}{EOS}")
        buf.append(ASSISTANT)
        return "".join(buf)

    # ------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"merges": self.merges, "specials": self.specials,
                   "corpus_hash": self.corpus_hash, "kind": "byte_bpe_v1"}
        path.write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        d = json.loads(Path(path).read_text())
        return cls(d["merges"], d["specials"], d.get("corpus_hash", ""))

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.specials)

    def stats(self) -> dict:
        return {"vocab_size": self.vocab_size, "merges": len(self.merges),
                "specials": len(self.specials), "corpus_hash": self.corpus_hash}
