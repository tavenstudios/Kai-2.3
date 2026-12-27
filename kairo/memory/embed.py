"""Deterministic local embeddings — no network, no model download.

Hashed feature embedding (token unigrams + bigrams + char trigrams) projected into
a fixed 512-d space with IDF-ish weighting, L2-normalised. It is not a neural
sentence encoder and is not advertised as one; it is a fast, dependency-free
retrieval baseline that works offline. `EMBED_BACKEND` documents the upgrade path
for a real encoder once weights can be hosted.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

DIM = 512
EMBED_VERSION = "hashed-features-v1"
EMBED_BACKEND = "local/hashed-features (upgrade path: hosted sentence encoder)"

WORD_RE = re.compile(r"[a-z0-9_]+")
STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "for", "on",
        "with", "that", "this", "as", "be", "are", "was", "i", "you", "my", "me"}


def _bucket(feature: str) -> tuple[int, float]:
    h = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    v = int.from_bytes(h[:8], "big")
    return v % DIM, (1.0 if (v >> 63) & 1 else -1.0)


def _stem(word: str) -> str:
    """Very light suffix stripping (not a linguistic stemmer) to improve lexical recall."""
    for suffix in ("ing", "edly", "ies", "es", "ed", "ly", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def embed_text(text: str) -> list[float]:
    vec = [0.0] * DIM
    t = (text or "").lower()
    words = [_stem(w) for w in WORD_RE.findall(t) if w not in STOP and len(w) > 1]
    counts: Counter[str] = Counter(words)
    for w in words:
        counts[f"w:{w}"] += 1
    for a, b in zip(words, words[1:]):
        counts[f"b:{a}_{b}"] += 1
    for w in set(words):
        padded = f"#{w}#"
        for i in range(len(padded) - 2):
            counts[f"c:{padded[i:i+3]}"] += 1
    for feat, n in counts.items():
        idx, sign = _bucket(feat)
        vec[idx] += sign * (1.0 + math.log(n))
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


def summarize(text: str, max_chars: int = 420) -> str:
    """Extractive summary built from the highest-scoring sentences (no model needed)."""
    if len(text) <= max_chars:
        return text.strip()
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    words = [w for w in WORD_RE.findall(text.lower()) if w not in STOP]
    freq = Counter(words)
    scored = []
    for i, s in enumerate(sentences):
        if len(s.split()) < 4:
            continue
        score = sum(freq[w] for w in WORD_RE.findall(s.lower()) if w not in STOP)
        scored.append((score / (len(s.split()) ** 0.5), i, s.strip()))
    scored.sort(reverse=True)
    chosen, total = [], 0
    for _, i, s in sorted(scored[:8], key=lambda x: x[1]):
        if total + len(s) > max_chars:
            break
        chosen.append(s)
        total += len(s)
    return " ".join(chosen) or text[:max_chars]
