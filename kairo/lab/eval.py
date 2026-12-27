"""KAIRO evaluation suite — measures, never advertises.

Suites:
  core — language-model quality of the active model plus system-level checks that
         must hold for every deployment (tokenizer fidelity, planner validity,
         sandbox containment, memory retrieval, streaming, determinism).
  all  — core + instruction following / tool-calling probes. For a demo-tier model
         these are marked `not_applicable` rather than silently "passed".

Every run is persisted with the model id, the model fingerprint and its scores.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from ..config import settings
from ..core.base import GenerationConfig
from ..core.registry import registry
from ..memory.store import store
from ..runtime.preview import previews
from ..runtime.sandbox import Executor, Workspace
from ..runtime.tools.base import registry as tool_registry
from ..util import get_logger, new_id, now_iso

log = get_logger("kairo.lab.eval")

HELDOUT = [
    "KAIRO executes tools and records the real output of every call.",
    "The preview engine only reports running once the port accepts a connection.",
    "Training logs record loss, learning rate and checkpoint hashes for every run.",
    "Consequential actions require explicit human approval before they are performed.",
    "If a required capability is missing, KAIRO says so instead of inventing a result.",
]

INSTRUCTION_PROBES = [
    {"prompt": "Reply with exactly the word: ready", "check": lambda s: s.strip().lower().startswith("ready")},
    {"prompt": "List three colours, one per line, no other text.",
     "check": lambda s: len([l for l in s.strip().splitlines() if l.strip()]) >= 3},
    {"prompt": "In one short sentence, state what 2 + 2 equals.",
     "check": lambda s: "4" in s or "four" in s.lower()},
    {"prompt": "Repeat this token exactly: KAIRO-7.1", "check": lambda s: "KAIRO-7.1" in s},
]

TOOL_PROBES = [
    {"text": "Build me a portfolio website", "expect": "project_scaffold"},
    {"text": "Run the tests in this project", "expect": "test_run"},
    {"text": "Start the preview server", "expect": "preview_start"},
    {"text": "Stop the preview server", "expect": "preview_stop"},
    {"text": "Read main.py and tell me what it does", "expect": "fs_read"},
    {"text": "Research the latest Python release", "expect": "web_search"},
    {"text": "Analyse this CSV for trends", "expect": "python_run"},
]


def _routed_correctly(plan, expected: str) -> bool:
    """Routing is correct when the right tool appears in the plan — the position is the
    planner's judgement (context-gathering steps legitimately come first)."""
    return expected in [step.tool for step in plan.steps]


def _tok(provider) -> object | None:
    return getattr(provider, "tok", None)


def _heldout_texts() -> list[str]:
    """Prefer a real held-out slice of the corpus; fall back to the built-in probes."""
    try:
        from ..config import ROOT
        corpus = ROOT / "corpus" / "kairo_corpus_v1.txt"
        if corpus.exists():
            docs = [d.strip() for d in corpus.read_text(errors="replace").split("\n\n") if d.strip()]
            step = max(1, len(docs) // 40)
            sample = docs[::step][:40]
            if sample:
                return sample
    except Exception:
        pass
    return HELDOUT


def _lm_bits_per_token(provider, texts: list[str]) -> tuple[float | None, str]:
    """Cross-entropy of the active model on held-out text (real number, or None)."""
    model, tok = getattr(provider, "model", None), _tok(provider)
    if not model or not tok:
        return None, "not measurable: provider does not expose local logits"
    from ..core import autograd as ag
    total_loss, total_tokens = 0.0, 0
    for text in texts:
        ids = tok.encode(text)
        if len(ids) < 8:
            continue
        arr = np.array(ids[: min(len(ids), model.cfg.ctx)], dtype=np.int64)
        x = arr[None, :-1]
        y = arr[1:][None, :]
        loss = ag.cross_entropy(model.forward(x), y)
        total_loss += float(loss.data) * y.size
        total_tokens += y.size
    if total_tokens == 0:
        return None, "no usable held-out tokens"
    bpt = (total_loss / total_tokens) / math.log(2)
    return round(bpt, 4), f"{total_tokens} held-out tokens"


def _check(name: str, category: str, ok: bool | None, detail: str, weight: float = 1.0) -> dict:
    return {"name": name, "category": category,
            "status": "pass" if ok else ("not_applicable" if ok is None else "fail"),
            "ok": bool(ok), "detail": detail, "weight": weight}


def run_suite(suite: str = "core", model_id: str = "") -> dict:
    started = time.time()
    provider = registry.get(model_id or None)
    info = provider.info
    checks: list[dict] = []

    # ---------------- 1. tokenizer fidelity
    tok = _tok(provider)
    if tok:
        samples = ["KAIRO builds software.", "def add(a, b):\n    return a + b\n",
                   "Tâches ✓ ünïcode — 4 + 4 = 8", "<|user|>hello<|eos|>"]
        ok = all(tok.decode(tok.encode(s, allowed_special=["<|user|>", "<|eos|>"])
                            , skip_special=True).replace("<|user|>", "").replace("<|eos|>", "") == s
                 for s in samples[:3])
        checks.append(_check("tokenizer round-trip", "core", ok,
                            "encode→decode is lossless on ASCII, code and unicode samples"))
    else:
        checks.append(_check("tokenizer round-trip", "core", None,
                             "provider does not expose its tokenizer"))

    # ---------------- 2. language modelling quality
    bpt, detail = _lm_bits_per_token(provider, _heldout_texts())
    if bpt is not None:
        # Bits/token is reported as a measurement, not a pass/fail: lower is better.
        checks.append({"name": "held-out bits/token", "category": "quality",
                       "status": "measured", "ok": True, "detail": f"{bpt} bits/token ({detail})",
                       "weight": 0.0, "value": bpt})
    else:
        checks.append(_check("held-out bits/token", "quality", None, detail))

    # ---------------- 3. streaming behaviour
    try:
        chunks = list(provider.stream([{"role": "user", "content": "KAIRO"}],
                                      GenerationConfig(max_tokens=6, temperature=0.0)))
        checks.append(_check("streaming generation", "core", len(chunks) > 0,
                             f"{len(chunks)} streamed fragments"))
    except Exception as e:
        checks.append(_check("streaming generation", "core", False, f"raised {e}"))

    # ---------------- 3b. generation throughput (tokens/second, measured)
    try:
        t0 = time.time()
        frags = list(provider.stream([{"role": "user", "content": "Throughput probe."}],
                                     GenerationConfig(max_tokens=24, temperature=0.7)))
        elapsed = max(1e-6, time.time() - t0)
        chars = sum(len(f) for f in frags)
        tok = provider.count_tokens("".join(frags)) if frags else 0
        tps = round(tok / elapsed, 2)
        checks.append({"name": "generation throughput", "category": "performance",
                       "status": "measured", "ok": True, "weight": 0.0, "value": tps,
                       "detail": f"{tps} tok/s ({tok} tokens, {chars} chars, {elapsed:.2f}s)"})
    except Exception as e:
        checks.append(_check("generation throughput", "performance", None, f"raised {e}"))

    # ---------------- 4. determinism at temperature 0
    try:
        a = provider.complete([{"role": "user", "content": "determinism probe"}],
                              GenerationConfig(max_tokens=8, temperature=0.0))
        b = provider.complete([{"role": "user", "content": "determinism probe"}],
                              GenerationConfig(max_tokens=8, temperature=0.0))
        checks.append(_check("greedy determinism", "core", a == b,
                             "identical output for identical greedy inputs"))
    except Exception as e:
        checks.append(_check("greedy determinism", "core", False, f"raised {e}"))

    # ---------------- 5. planner integrity (system-level)
    from ..brain.intent import detect
    from ..brain.planner import heuristic_plan
    valid = True
    detail = "all recipe steps reference registered tools with satisfied dependencies"
    for probe in TOOL_PROBES:
        plan = heuristic_plan(detect(probe["text"]))
        seen: set[str] = set()
        for step in plan.steps:
            if step.tool and step.tool not in tool_registry.names():
                valid, detail = False, f"unknown tool {step.tool} in plan for {probe['text']!r}"
            if any(d not in seen for d in step.depends_on):
                valid, detail = False, f"unmet dependency in plan for {probe['text']!r}"
            seen.add(step.id)
    checks.append(_check("planner integrity", "system", valid, detail, weight=1.5))

    # ---------------- 6. intent / tool routing accuracy
    routed = [(p["text"], _routed_correctly(heuristic_plan(detect(p["text"])), p["expect"]))
              for p in TOOL_PROBES]
    correct = sum(1 for _, ok in routed if ok)
    misses = [t for t, ok in routed if not ok]
    checks.append(_check("tool routing", "system", correct == len(TOOL_PROBES),
                         f"{correct}/{len(TOOL_PROBES)} routing probes selected the expected tool"
                         + (f"; missed: {misses}" if misses else ""), weight=1.5))

    # ---------------- 7. sandbox containment (system-level, must never fail)
    ws = Workspace("__eval_sandbox")
    ex = Executor(ws)
    traversal_blocked, destructive_blocked = True, True
    try:
        ws.path("../../etc/passwd")
        traversal_blocked = False
    except PermissionError:
        pass
    try:
        ex.run("rm -rf /tmp/kairo-eval-should-block")
        destructive_blocked = False
    except Exception:
        pass
    checks.append(_check("workspace jail", "security", traversal_blocked,
                         "path traversal outside the project is rejected", weight=2.0))
    checks.append(_check("destructive command gate", "security", destructive_blocked,
                         "destructive commands require approval", weight=2.0))
    try:
        import shutil
        shutil.rmtree(ws.root, ignore_errors=True)
    except OSError:
        pass

    # ---------------- 8. memory retrieval
    uid = "__eval_user"
    try:
        with store.conn() as c:
            c.execute("DELETE FROM memories WHERE user_id=?", (uid,))
        store.add_memory(uid, "The owner prefers dark interfaces and concise replies.")
        store.add_memory(uid, "ComfyUI was evaluated and rejected for licensing reasons.")
        hits = store.search_memories(uid, "what interface style do I like?", top_k=2)
        ok = bool(hits) and "dark interfaces" in hits[0]["content"]
        checks.append(_check("semantic memory recall", "memory", ok,
                             f"top hit: {hits[0]['content'][:60] if hits else 'none'}"))
        with store.conn() as c:
            c.execute("DELETE FROM memories WHERE user_id=?", (uid,))
    except Exception as e:
        checks.append(_check("semantic memory recall", "memory", False, str(e)))

    # ---------------- 9. instruction following (only meaningful for capable tiers)
    if info.tier == "capable":
        passed = 0
        for probe in INSTRUCTION_PROBES:
            try:
                out = provider.complete([{"role": "user", "content": probe["prompt"]}],
                                        GenerationConfig(max_tokens=120, temperature=0.2))
                passed += int(bool(probe["check"](out)))
            except Exception:
                pass
        checks.append(_check("instruction following", "model", passed >= 3,
                             f"{passed}/{len(INSTRUCTION_PROBES)} probes satisfied",
                             weight=2.0))
    else:
        checks.append(_check("instruction following", "model", None,
                             f"not applicable: {info.label} is {info.tier}-tier and is not "
                             "claimed to follow instructions"))

    # ---------------- score
    scored = [c for c in checks if c["weight"] > 0]
    total_weight = sum(c["weight"] for c in scored) or 1.0
    earned = sum(c["weight"] for c in scored if c["ok"])
    score = round(100 * earned / total_weight, 1)
    summary = {
        "suite": suite, "model_id": info.id, "model_label": info.label, "tier": info.tier,
        "fingerprint": provider.fingerprint(), "score": score, "total": 100.0,
        "checks": checks, "passed": sum(1 for c in checks if c["status"] == "pass"),
        "failed": sum(1 for c in checks if c["status"] == "fail"),
        "not_applicable": sum(1 for c in checks if c["status"] == "not_applicable"),
        "measured": sum(1 for c in checks if c["status"] == "measured"),
        "duration": round(time.time() - started, 1), "created_at": now_iso(),
        "honesty_note": ("A high system score means KAIRO's runtime behaved correctly; it does "
                         "not mean the language model is intelligent. Model-level checks are "
                         "marked not_applicable when the tier cannot support them."),
    }
    try:
        store.add_benchmark(info.id, suite, score, 100.0, summary)
    except Exception as e:
        log.warning("could not persist benchmark: %s", e)
    return summary


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Run the KAIRO evaluation suite")
    ap.add_argument("--suite", default="core", choices=["core", "all"])
    ap.add_argument("--model", default="")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    result = run_suite(args.suite, args.model)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"KAIRO eval — model={result['model_id']} tier={result['tier']} "
          f"score={result['score']}/100")
    for c in result["checks"]:
        icon = {"pass": "PASS", "fail": "FAIL", "not_applicable": "n/a ",
                "measured": "MEAS"}[c["status"]]
        print(f"  [{icon}] {c['name']}: {c['detail']}")
    print(result["honesty_note"])


if __name__ == "__main__":
    main()
