# Intelligence layer — audit and upgrade plan

Status: **plan for owner review**. Prepared after a code audit and live environment probes
on 2026-12-30 (UTC). No component described here as "working" is working unless the
evidence is named.

---

## 1. Audit of the current intelligence layer

### 1.1 What exists

| Component | File | Lines | Real state |
|---|---|---|---|
| Provider contract (`complete`, `stream`, `health`, `fingerprint`) | `kairo/core/base.py` | 84 | sound; three implementations conform |
| In-repo transformer + AdamW + LoRA | `kairo/core/nano.py` | 255 | trains and generates; **demo tier only** |
| Reverse-mode autograd | `kairo/core/autograd.py` | 281 | gradient-checked on all 28 parameter tensors |
| Byte-level BPE tokenizer | `kairo/core/tokenizer.py` | 169 | lossless round-trip, tested |
| Nano provider (checkpoint-backed) | `kairo/core/nano_provider.py` | 118 | **verified**: 1.07 M params, 109 tok/s, cannot follow instructions |
| GGUF provider | `kairo/core/gguf.py` | 98 | **never executed** — no GGUF file and (until this audit) no llama-cpp runtime |
| OpenAI-compatible provider | `kairo/core/openai_compat.py` | 109 | **never executed** against a live endpoint |
| Registry, tiers, health cache | `kairo/core/registry.py` | 153 | builds, selects, caches health for 20 s |
| Model routes | `kairo/api/app.py:311-330` | — | list / health / set-active only |

### 1.2 Defects found in the audit

| # | Defect | Location | Consequence |
|---|---|---|---|
| A1 | A discovered GGUF is labelled `tier=capable` before any probe runs | `kairo/core/gguf.py:91` | a broken or unreachable model is advertised as capable-grade |
| A2 | The hosted provider sets `available=True` at construction | `kairo/core/registry.py:66` | an unreachable endpoint reports itself as available until something fails |
| A3 | No runtime attach path: GGUF discovery is a directory scan at boot; the endpoint comes from env only | `registry.rebuild()` | attaching a model requires editing env and restarting the process |
| A4 | `health()` for GGUF reports "loaded", not "generates correctly" | `kairo/core/gguf.py:80` | "healthy" can mean "loaded and useless" |
| A5 | No capability verification: the instruction probes in `lab/eval.py:245` run only if `tier == "capable"` — i.e. only after the tier was already awarded | `lab/eval.py` | circular: nothing can ever *earn* the tier |
| A6 | GGUF metadata (parameter count, context, licence) is never read from the file | `gguf.discover_gguf_models()` | the UI must show "unknown", and licence attribution is a guess |
| A7 | No admission control against free memory | — | a 2 B model on this 3.9 GiB host would be OOM-killed instead of refused with arithmetic |
| A8 | Neither adapter implements tool calling, yet the hosted model claims `supports_tools=True` | `registry.py:66` | an untested capability is advertised |
| A9 | Demo-tier chat produces degenerate tokens with only a generic notice | `brain/orchestrator.py:94-124` | honest, but a poor first impression with no path forward |

None of these break the agent runtime, projects, memory or UI. They are confined to the
intelligence layer, which is exactly the layer to be upgraded.

### 1.3 What is genuinely verified today

- Real generation through the product: `kairo-nano-1`, 1,069,824 params, val loss
  4.1122, **109 tok/s** measured, streaming verified.
- Tier gating works: a `demo` model cannot reach the planning or patch-writing paths.
- Agent mode builds and verifies software without the model (deterministic planner +
  tools), so **upgrading the model cannot break the agent runtime**.
- 99 tests pass; eval score 91.7 with model-level checks marked `not_applicable`.

---

## 2. Environment verdict (measured, not assumed)

| Fact | Measurement | Consequence |
|---|---|---|
| CPU | 2 vCPU, AVX-512 (`icelake-server` per compiler flags) | CPU inference is viable; llama.cpp picks SIMD kernels |
| RAM | 3,939 MiB total, ~3,500 MiB available, no swap | ceiling for weights + KV + KAIRO + previews |
| Disk | 19 GB free | several GGUF files fit |
| Compiler | gcc/g++ 12.2, make 4.3 | native build possible |
| cmake/ninja | absent system-wide, **installed from PyPI into `.venv`** (cmake 4.5.2, ninja 1.13.2) | build toolchain obtainable without root |
| `llama-cpp-python` | sdist on PyPI reachable (HTTP 200); source build launched | in-process GGUF runtime is buildable here |
| huggingface.co / cdn-lfs / objects.githubusercontent.com | **HTTP 000 (blocked)** | **no third-party weights can be downloaded in this sandbox** |
| api.openai.com / openrouter.ai / api.together.xyz / api.groq.com | **HTTP 000 (blocked)** | **the app cannot reach a hosted model from this sandbox either** |

The honest conclusion: **in this sandbox the only model that can run is one whose weights
already exist locally** — KAIRO's own nano checkpoint. Everything else must be built and
verified against substitutes, then proven the moment real weights exist.

---

## 3. Model research (published numbers, not vibes)

Instruction-following quality is the property that matters, so IFEval is the anchor.
Tool calling (BFCL) matters because KAIRO is an agent. Sizes are the Q4_K_M GGUF file.

| Candidate | Params | Q4_K_M file | IFEval | Other published | Licence | Verdict |
|---|---|---|---|---|---|---|
| **Qwen3.5-2B-Instruct** | 2.27 B | 1.23 GB | 78.6 (thinking) / 61.2 (non-thinking) | MMLU-Redux 79.6, BFCL v4 43.6 | Apache-2.0 | best quality that a 8 GB host runs; **too big here** (Unsloth plans 3.5 GB RAM) |
| **Qwen3.5-0.8B-Instruct** | 0.87 B | ~0.5 GB | 44–52 | weakest precision scores in independent tests | Apache-2.0 | **the realistic in-sandbox pick** (~1–2 GB RSS) |
| SmolLM3-3B-Instruct | 3 B | ~1.9 GB | 76.7 (71.2 reasoning) | BFCL 92.3 reported, 128 K ctx | Apache-2.0 | excellent, but ~3.7 GB resident — no room beside KAIRO |
| Qwen3-1.7B | 1.7 B | ~1.0 GB | 72.5–74.2 | solid tool calling | Apache-2.0 | good compromise for a 6–8 GB host |
| Llama 3.2 1B Instruct | 1.26 B | ~0.8 GB | 59.5 | BFCL v2 **25.7** (weak tools) | Llama community | not an agent model; weak function calling |
| Gemma 3 1B | 1 B | ~0.8 GB | n/a | MMLU 38.8, GSM8K 62.8 | Gemma terms | knowledge-poor; restrictive licence terms |
| Qwen3.5-4B | 4.66 B | 2.7 GB | 87.4 | best sub-5B | Apache-2.0 | 5.5 GB planned RAM — outside this host |

**Selection for this sandbox:** Qwen3.5-0.8B-Instruct Q4_K_M — it is the largest model whose
*planned* footprint (≈1–2 GB) leaves room for KAIRO (125 MB) plus preview servers inside
3.9 GiB. It is a real instruction-follower, not a demo checkpoint, and its limits
(arithmetic, precision, long output constraints) will be measured by the verification
battery rather than assumed.

**Selection for the owner's own machine:** Qwen3.5-2B-Instruct Q4_K_M (1.23 GB file,
plan 3.5 GB RAM) or SmolLM3-3B on 8 GB. Same code, different `models/` contents.

This corrects `docs/MODEL_SELECTION.md`, which previously printed a 2.1 GB resident
estimate for the 2B. Unsloth's published planning figure is 3.5 GB; that is what the
admission check will use.

---

## 4. Upgrade plan

Seven work packages, each with an acceptance criterion that can be executed. Ordered so
the runtime never depends on weights existing.

### WP1 — Real GGUF runtime (no more untested adapter)
- Build `llama-cpp-python` from source into `.venv` (toolchain already proven above).
- Load weights, stream tokens, honour stop sequences, report real load errors.
- Parse GGUF metadata directly (architecture, parameter count, context length, quant,
  licence tags) so the UI states facts read from the file, not guesses.
- **Acceptance:** a GGUF placed in `models/` loads, generates and reports its own
  metadata — *executed when weights exist*; the parser is unit-tested against a
  spec-correct synthetic GGUF now.

### WP2 — Hosted adapter hardened
- Timeouts, retry with backoff on 5xx, honest error surfacing, `/models` probe plus a
  1-token generation probe, streaming cancel.
- Optional tool-calling passthrough **only** when the endpoint and model declare it.
- **Acceptance:** verified end-to-end against a **real local OpenAI-compatible server**
  (a mock serving stack on localhost), including failure paths (500, malformed SSE,
  timeout, unreachable).

### WP3 — Runtime attach without restarts
- `POST /api/models/attach` (hosted: url/model/key), `POST /api/models/upload` (GGUF),
  `DELETE /api/models/{id}` — persisted in SQLite, registry rebuilt in place.
- **Acceptance:** attach a hosted endpoint through the API and use it in the next chat
  turn with no process restart.

### WP4 — Capability verification (the honesty core)
- A fixed battery of deterministic probes: exact-instruction compliance, constrained
  output (JSON only / one word / no digits), arithmetic, refusal, and a tool-selection
  probe driving KAIRO's own tools.
- A model is `tier=capable` **only** after passing thresholds; otherwise `unverified`.
- Record: model id, file SHA-256, provider, endpoint, scores, timestamp, KAIRO git commit.
- **Acceptance:** a model that cannot follow instructions is *reported as unverified*
  even if it is named "Qwen3.5-2B-Instruct"; the nano checkpoint is reported as demo
  with measured scores.

### WP5 — Health + admission control
- Health = reachable **and** generated something valid; cached 20 s, forceable.
- Refuse to load weights whose (file size × ~1.2 + 0.6 GB KV/overhead) exceeds free RAM,
  with the arithmetic shown to the user.
- **Acceptance:** a 2 B GGUF on this host is refused with numbers, not OOM-killed.

### WP6 — Product surface (preserve everything)
- Model panel: tier badge, verified/unverified state, health, metadata read from the
  file, attach/upload forms, verification report, switch.
- Chat keeps streaming, agent mode, approvals, projects, preview, memory untouched.
- Demo tier keeps its honest notice but gains a one-click "attach a real model" path.
- **Acceptance:** every control calls a live route; no dead buttons.

### WP7 — Regression + docs
- Tests for: GGUF metadata parser (synthetic file), hosted adapter against the local
  mock (stream, errors, retries), attach/verify flow, admission refusal, tier gating.
- Update `MODEL_SELECTION.md` (corrected numbers), `DEVELOPMENT_STATUS.md`,
  `MODEL_UPGRADE_PLAN.md` (this file, with results), `API.md`.
- **Acceptance:** full suite green; status doc states exactly what is verified with real
  weights (possibly "nothing yet — blocked on weights") and what is verified by proxy.

---

## 5. What will not change

The agent runtime, tool layer, executor, verifier, approvals, workspace, preview engine,
memory and UI shell are working and tested. The upgrade touches only `kairo/core/*`, the
model routes, the model panel, and the eval/verification paths. No component is replaced
without the existing tests continuing to pass.

## 6. What will not be claimed

- That any third-party model is attached until its weights exist and it generates.
- That a model is "capable" until the probe battery passes and the result is stored.
- That KAIRO trained weights it did not train.
- That CPU inference on 2 vCPU is fast — throughput will be measured and published.

## 6.5 Implementation results (this session)

| WP | State | Evidence |
|---|---|---|
| WP1 GGUF runtime | **built and exercised, waiting for weights** | `gguf_meta.py` parser verified against spec-shaped files (6 tests incl. corrupt/truncated/unknown-version rejection, parameter count computed from the tensor directory); `llama-cpp-python` compiled from source into `.venv`; `GGUFProvider` loads lazily, reads its own metadata, streams |
| WP2 hosted adapter | **done, verified against a live socket** | retries on 5xx with backoff, fast-fail on 4xx, `/models` + generation health probe, honest `available`; tested against a real local HTTP server incl. 500, malformed and unreachable cases |
| WP3 runtime attach | **done** | `POST /api/models/attach`, `/rescan`, `DELETE /api/models/{id}`; attached rows persist in SQLite and rebuild the registry in place — proven by attaching over HTTP with no restart |
| WP4 verification | **done** | 6 probes, critical-probe rule, per-probe raw output, fingerprint, measured tok/s; a chatty model is graded `unverified`, a compliant one `capable`, and the nano checkpoint is pinned to `demo` regardless of score |
| WP5 health + admission | **done** | health = loaded **and** generated tokens; `admission()` refuses files whose estimate exceeds 85 % of MemAvailable, printing `weights × 1.05 + KV + 300 MiB` |
| WP6 UI | **done** | model panel: runtime status, per-model tier badge, metadata, Use / Verify / Health / Remove, attach form, rescan; verification report rendered per probe |
| WP7 tests + docs | **done** | `tests/test_gguf_and_models.py` (6), `tests/test_model_upgrade.py` (13); suite 118 green |

Live end-to-end through the product API (mock serving stack, detached afterwards):

```
attach   -> attached-395ec576   tier=unverified
health   -> ok: reachable; advertised models: ['mock-instruct-1.7b']
verify   -> verdict=capable 6/6 · 47.1 tok/s · fingerprint c2b349eb86c5
tiers    -> kairo-nano-1 demo | attached-395ec576 capable
```

The mock was removed once measured, so nothing untrue is left attached. The verification
row remains in the audit history, keyed to the model id it graded.

Runtime evidence (after the build finished):

```
$ .venv/bin/python -c "from kairo.core.gguf import llama_cpp_available; print(llama_cpp_available())"
(True, 'llama-cpp-python importable')            # llama-cpp-python 0.3.38, built from source
POST /api/models/rescan    -> gguf-synthetic-probe  tier=unverified
   metadata from the file  -> 32,768 params · F16 · ctx 2048 · apache-2.0
GET  /api/models/health    -> ok:false  "failed to load model from file" (no tensor data)
GET  /api/health           -> 200       (a corrupt file cannot take the platform down)
```

**Still unproven, and labelled as such in the product:** inference from real weights. No
GGUF file exists in this sandbox and no weight host is reachable. The first file placed in
`models/` will be loaded, measured and tiered by exactly the code exercised above.

## 7. Decision needed

**Resolved:** the owner will place a GGUF in the workspace, optimised for *balanced*
quality (Qwen3-1.7B-Instruct class). Decision recorded in `MODEL_SELECTION.md` §10.

The one input I cannot produce myself is weights. Everything in WP1–WP7 is
weight-independent, but the final proof (a real model answering a real question in the
product) needs one of: a GGUF file placed in this workspace, or KAIRO run somewhere that
can reach an endpoint. Until then the plan delivers a verified pipeline with the
capability verdict honestly reading `unverified`, and the nano checkpoint staying `demo`.
