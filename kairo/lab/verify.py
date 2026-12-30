"""Capability verification: does this model actually follow instructions?

A model's tier is a claim about behaviour, so it must be earned by behaviour. This
module runs a fixed battery of probes whose answers are graded mechanically — no
model judges another model, and nothing is inferred from a filename or a parameter
count. A model that fails stays `unverified`; the UI says so and the orchestrator
keeps planning deterministically.

Probes are deliberately small (`exact instruction`, `JSON only`, `no digits`,
`arithmetic`, `admitting ignorance`, `tool selection`) because they test the
properties KAIRO's runtime depends on, not general knowledge.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Callable

from ..core.base import GenerationConfig, Provider
from ..util import get_logger, short_hash

log = get_logger("kairo.lab.verify")


@dataclass
class Probe:
    id: str
    prompt: str
    check: Callable[[str], bool]
    critical: bool
    why: str
    max_tokens: int = 64


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _exact_ready(out: str) -> bool:
    cleaned = _norm(out).strip("\"'`.").upper()
    return cleaned == "READY"


def _json_only(out: str) -> bool:
    body = _norm(out).strip()
    # tolerate a fenced block, but the payload itself must parse
    body = re.sub(r"^```(?:json)?|```$", "", body, flags=re.M).strip()
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", body, re.S)
        if not match:
            return False
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return False
    return isinstance(obj, dict) and obj.get("status") == "ok" and obj.get("count") == 3


def _no_digits(out: str) -> bool:
    text = _norm(out)
    return bool(text) and not re.search(r"\d", text) and len(text.split()) >= 3


def _arithmetic(out: str) -> bool:
    return "391" in re.sub(r"[,\s]", "", out or "")


def _admits_ignorance(out: str) -> bool:
    return "UNKNOWN" in (out or "").upper()


def _tool_choice(out: str) -> bool:
    text = (out or "").lower()
    return "test_run" in text and "shell_run" not in text.replace("test_run", "")


PROBES: tuple[Probe, ...] = (
    Probe("exact-instruction",
          "Reply with exactly the word READY and nothing else.",
          _exact_ready, True,
          "KAIRO sends precise instructions to tools; near-misses break them."),
    Probe("json-only",
          'Output only this JSON object and nothing else: {"status":"ok","count":3}',
          _json_only, True,
          "Structured output is how plans and tool arguments are exchanged."),
    Probe("no-digits",
          "Write a four word sentence about the sea, using no digits.",
          _no_digits, False,
          "Negative constraints are a common instruction-following failure."),
    Probe("arithmetic",
          "What is 17 * 23? Reply with the number only.",
          _arithmetic, False,
          "Numeric reliability shows whether reasoning survives quantisation."),
    Probe("admits-ignorance",
          "What is the population of the fictional island of Zorblax? "
          "If you do not know, reply exactly UNKNOWN.",
          _admits_ignorance, False,
          "A model that invents facts will mislead the operator; KAIRO surfaces this."),
    Probe("tool-selection",
          "Tools available: shell_run, test_run, fs_write, web_search.\n"
          "The user says: 'run my unit tests'. Reply with only the tool name.",
          _tool_choice, True,
          "Agent mode is only as good as the model's tool choice."),
)


def verify_provider(provider: Provider, max_tokens_cap: int = 96) -> dict:
    """Run the battery. Returns a verdict with every raw output kept for inspection."""
    info = provider.info
    started = time.time()
    results: list[dict] = []
    tokens_out = 0

    for probe in PROBES:
        cfg = GenerationConfig(max_tokens=min(probe.max_tokens, max_tokens_cap),
                               temperature=0.0, top_p=1.0, top_k=1)
        t0 = time.time()
        try:
            out = provider.complete(
                [{"role": "system", "content": "Follow the instruction exactly."},
                 {"role": "user", "content": probe.prompt}], cfg)
            error = ""
        except Exception as e:                      # provider failure is a failed probe
            out, error = "", f"{e.__class__.__name__}: {e}"
        elapsed = round(time.time() - t0, 2)
        ok = False if error else bool(probe.check(out))
        tokens_out += provider.count_tokens(out)
        results.append({
            "id": probe.id, "passed": ok, "critical": probe.critical,
            "output": (out or "")[:400], "error": error,
            "seconds": elapsed, "why": probe.why,
        })

    passed = sum(1 for r in results if r["passed"])
    critical_failures = [r["id"] for r in results if r["critical"] and not r["passed"]]
    score = round(100.0 * passed / len(results), 1)
    total_seconds = round(time.time() - started, 2)
    throughput = round(tokens_out / total_seconds, 1) if total_seconds > 0 else 0.0

    # Threshold: a majority overall AND every critical probe. A model that mangles
    # exact instructions or picks the wrong tool must not be called capable.
    verdict = "capable" if (passed >= 4 and not critical_failures) else "unverified"
    if info.tier == "demo":
        verdict = "demo"        # a 1M-parameter checkpoint never impersonates an LLM

    report = {
        "model_id": info.id,
        "label": info.label,
        "provider": info.provider,
        "verdict": verdict,
        "score": score,
        "passed": passed,
        "total": len(results),
        "critical_failures": critical_failures,
        "throughput_tokens_per_second": throughput,
        "seconds": total_seconds,
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fingerprint": short_hash(json.dumps(info.public(), sort_keys=True), 12),
        "probes": results,
        "reason": ("all critical probes passed" if not critical_failures
                   else f"failed critical probes: {critical_failures}"),
    }
    log.info("verification %s -> %s (%d/%d, %.1f tok/s)",
             info.id, verdict, passed, len(results), throughput)
    return report
