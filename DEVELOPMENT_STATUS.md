# DEVELOPMENT STATUS — KAIRO 7.1

**Product:** KAIRO 7.1 — Autonomous Intelligence System
**Created by:** TAVEN STUDIOS · CEO: Vaishnav Gupta and the TAVEN STUDIOS team
**Current phase:** 7 (integration & reliability) — phases 1–6 complete, phase 8 documented
and partially blocked by infrastructure
**Last updated:** 2026-12-27 (UTC)

---

## 1. Completed components

| Area | Module | State |
|---|---|---|
| Configuration, logging, audit | `kairo/config.py`, `kairo/util.py` | ✅ |
| Reverse-mode autograd (NumPy) | `kairo/core/autograd.py` | ✅ gradient-checked |
| Decoder-only transformer + training ops | `kairo/core/nano.py` | ✅ trained, checkpointed |
| Byte-level BPE tokenizer + chat template | `kairo/core/tokenizer.py` | ✅ lossless round-trip |
| Provider interface (3 providers) | `kairo/core/{base,nano_provider,gguf,openai_compat}.py` | ✅ hosted verified live; GGUF awaiting weights |
| GGUF container reader (metadata from the file) | `kairo/core/gguf_meta.py` | ✅ spec-tested |
| Capability verification battery | `kairo/lab/verify.py` | ✅ 6 graded probes |
| Model registry, tiers, attach/rescan/verify | `kairo/core/registry.py` | ✅ runtime attach |
| Intent + requirement extraction | `kairo/brain/intent.py` | ✅ 12 intents |
| Planner (heuristic + validated model plans) | `kairo/brain/planner.py` | ✅ 11 recipes |
| Executor (deps, retries, repair, cancel, checkpoints) | `kairo/brain/executor.py` | ✅ |
| Verifier (artefact/process/exit-code evidence) | `kairo/brain/verifier.py` | ✅ |
| Approval broker (blocking, deny-on-timeout) | `kairo/brain/approvals.py` | ✅ |
| Orchestrator (chat vs agent, memory, honesty) | `kairo/brain/orchestrator.py` | ✅ |
| Sandbox (jail, rlimits, env scrub, timeouts) | `kairo/runtime/sandbox.py` | ✅ |
| Live preview engine + reverse proxy | `kairo/runtime/preview.py` | ✅ |
| 5 project scaffolds | `kairo/runtime/templates.py` | ✅ all runnable |
| 25 tools | `kairo/runtime/tools/*` | ✅ all registered & tested |
| Memory (SQLite, hashed embeddings, deletion, secret rejection) | `kairo/memory/*` | ✅ |
| Corpus, dataset validation, training, eval | `kairo/lab/*` | ✅ |
| HTTP API (53 routes), auth, rate limit, SSE | `kairo/api/*` | ✅ |
| Product UI (mobile-first, no build step) | `web/*` | ✅ |
| Docs, Docker, systemd, Makefile | `README.md`, `docs/*`, `Dockerfile`, `Makefile` | ✅ |

## 2. Verified capability matrix

| Claim | How it is verified | Result |
|---|---|---|
| Real model loads and streams tokens | `/api/chat` + `test_agent_turn_streams_and_reports_verification` | ✅ 109 tok/s measured |
| Builds a working project from one sentence | agent turns for 5 project kinds | ✅ static, FastAPI, CLI, game, data report |
| Executes and tests what it builds | `test_run` uses the stack's own verification command | ✅ pytest suite, selftest.py, bundle checks |
| Serves a live preview | TCP readiness + proxied HTTP fetch | ✅ `{"status":"ok","service":"Api Service"}` through the proxy |
| Refuses to claim unverified success | verifier + `test_executor_reports_failure_honestly` | ✅ returns `incomplete` with reasons |
| Sandbox contains the agent | `test_path_traversal_is_blocked`, `test_destroy_cmd requires approval` | ✅ |
| Approvals block consequential actions | `test_denied_approval_prevents_the_action` | ✅ |
| Memory is per-user and secret-free | `test_memory_is_isolated_between_users`, `test_memory_rejects_secrets` | ✅ |
| Training is reproducible & recorded | `data/run_nano-1-full-*.json` + `models/nano-1/model.npz.json` | ✅ |
| A worse model never replaces a better one | val-loss comparison in `lab/train.py` | ✅ (observed: 6.47 rejected vs 6.39 kept) |

## 3. Tests executed — actual results

```
$ .venv/bin/python -m pytest tests -q
120 passed, 5 warnings in 10.7s
```

Coverage by file:

| File | Tests | What it proves |
|---|---|---|
| `test_core_autograd.py` | 6 | finite-difference gradient check over **all** parameters; causality; LoRA isolation; optimiser convergence |
| `test_runtime_safety.py` | 12 | tokenizer fidelity; path traversal; backups; destructive-command gate; timeout; env sanitisation; real Python execution |
| `test_tools.py` | 20 | every tool's claimed behaviour, incl. all 5 scaffolds, preview lifecycle, export, git |
| `test_brain.py` | 20 | intent/routing, plan integrity, model-plan rejection, execution, cancellation, denied approval, verification |
| `test_memory_and_api.py` | 41 | memory isolation/deletion/secrets; auth (cookie + bearer); RBAC; agent SSE; dataset validation; eval persistence |
| `test_gguf_and_models.py` | 8 | GGUF container parsing: metadata, tensor-derived parameter count, arrays, corrupt/truncated/unknown-version rejection, resident estimate |
| `test_model_upgrade.py` | 13 | hosted adapter against a real local HTTP server (stream, 500 retry, unreachable); probe battery pass/fail; tier earned only on verdict; fingerprint invalidation; admission refusal |

## 3.5 Intelligence layer (upgraded this session)

| Capability | State | Evidence |
|---|---|---|
| GGUF metadata from the file itself | ✅ | parameter count summed from the tensor directory; tested against spec-written files |
| In-process GGUF inference | ✅ runtime built, ⏳ no weights | `llama-cpp-python 0.3.38` compiled from source; metadata-valid/weight-less file discovered → `unverified` → honest load failure with the server intact |
| Hosted/self-hosted adapter | ✅ verified live | attach → health → verify → tier over real HTTP; retries, fast-fail, streaming |
| Capability verification | ✅ | 6 probes; critical probes gate the verdict; raw output retained; fingerprint-bound |
| Honest tiering | ✅ | third-party models start `unverified`; only a stored passing verdict yields `capable`; nano is pinned to `demo` |
| Runtime attach/detach | ✅ | no restart required; persisted in SQLite |

The previous document's 2B resident estimate (2.1 GB) was wrong for planning: Unsloth
publishes 3.5 GB. Corrected in `docs/MODEL_SELECTION.md` §10, which picks
**Qwen3-1.7B-Instruct Q4_K_M** as the balanced target and **Qwen3.5-0.8B** as the floor.

## 4. Training run (real, not simulated)

| Field | Value |
|---|---|
| Run id | `nano-1-full-1798379009` |
| Preset / mode | `nano-1` / full fine-tune |
| Parameters | 1,069,824 |
| Steps / batch | 900 / 6 |
| Wall clock | 296.5 s (2 vCPU) |
| Final val loss | **4.1122** (5.9326 bits/token) |
| Held-out bits/token at eval time | **3.5267** over 594 tokens |
| Checkpoints | every 150 steps + final, atomic writes, 5 retained |
| Outcome | accepted as best (previous 6.3914 superseded) |
| Peak RSS | 1,326 MiB @ batch 8 → **kernel OOM-killed**; shipped config (batch 6 + `ulimit -v`) completes |
| Sample output (greedy, prompt `"KAIRO builds software by"`) | `' = re.compile(r"\n    return out'` |

**Interpretation, stated plainly:** the checkpoint learned corpus structure (Python-ish
syntax, KAIRO vocabulary) but **cannot follow instructions**. It is demo-tier by design
and is labelled as such in the API (`tier: demo`), the UI badge and every chat turn.

## 5. Evaluation suite result (stored in `benchmarks`)

```
model: kairo-nano-1 | tier: demo | score: 91.7/100
  [pass] tokenizer round-trip, streaming generation, greedy determinism,
         planner integrity, tool routing (7/7), workspace jail,
         destructive-command gate, semantic memory recall
  [measured] held-out 3.5267 bits/token (594 tokens) · throughput 109.03 tok/s
  [not_applicable] instruction following — demo tier cannot support the claim
```

System score measures **runtime correctness**, not model intelligence; the suite says so
in every stored row.

## 6. Files created

```
kairo/{config,util}.py
kairo/core/{autograd,tokenizer,nano,base,registry,nano_provider,gguf,openai_compat}.py
kairo/brain/{intent,planner,executor,verifier,approvals,orchestrator}.py
kairo/runtime/{sandbox,preview,templates}.py
kairo/runtime/tools/{base,fs,exec_tools,project,preview_tools,research,git_tools}.py
kairo/memory/{store,embed}.py
kairo/lab/{corpus,dataset,train,eval}.py
kairo/api/{app,auth}.py
web/{index.html,styles.css,app.js}
tests/{conftest,test_core_autograd,test_runtime_safety,test_tools,test_brain,test_memory_and_api}.py
docs/{ARCHITECTURE,SECURITY,MODEL_SELECTION,ENVIRONMENT_REPORT,API,DEPLOYMENT,ROADMAP}.md
corpus/manifest.json          (provenance + SHA-256 of the generated corpus)
{Dockerfile,Makefile,requirements.txt,env.example,.gitignore}
```

## 7. Known bugs and limitations

| # | Item | Severity | Note |
|---|---|---|---|
| 1 | Demo-tier model cannot follow instructions | expected | by design; labelled everywhere |
| 2 | No third-party weights obtainable here | infrastructure | HF + GitHub assets blocked (see ENVIRONMENT_REPORT §3) |
| 3 | Isolation is process-level, not a VM | accepted risk | documented in SECURITY.md §8, `Executor` is the substitution point |
| 4 | Session store is in-memory | low | restart signs users out; API keys keep working |
| 5 | Memory retrieval is lexical (hashed features) | known quality gap | neural encoder needs servable weights |
| 13 | No third-party weights in this sandbox, so real-model inference remains unproven | infrastructure | every weight host returns HTTP 000; adapters are built and the GGUF path is exercised the moment a file appears |
| 14 | llama-cpp-python must be compiled from source (no wheel for this platform) | build | ~40 min on 2 vCPU; now built here and scripted via `make runtime` |
| 6 | Agent turns re-derive intent per turn | low | the active project is reused, plan history is per-turn |
| 7 | Preview servers capped at 4 (LRU evicted) | by design | protects a 3.8 GiB host |
| 8 | `bash -c` + pinned PATH is required for project commands | fixed | a login shell reset PATH to `/usr/bin` and broke pytest/uvicorn |
| 9 | `preexec_fn` double-`setsid` killed every subprocess | fixed | found by end-to-end agent run, now covered by tests |
| 12 | Sign-in silently bounced back inside an iframe: `SameSite=lax` cookie dropped, and the bearer path only accepted API keys | fixed | login now returns a session token usable as `Authorization: Bearer`; cookie flags follow the transport (`None;Secure` on https); two tests added |
| 11 | Uptime used wall-clock time and reported ~40 h after a sandbox clock jump | fixed | now `time.monotonic()`; verified 3.2 s on a fresh boot |
| 10 | No headless browser automation | limitation | "browser agent" is preview + proxied interaction in this sandbox |

## 8. Missing infrastructure (blocked, not hidden)

1. **Weight host access** — cannot download Qwen/Llama/SmolLM weights. Adapters are ready.
2. **GPU** — no CUDA; ≥1.5B fine-tuning is a GPU job (documented, not simulated).
3. **Durable hosting** — sandbox processes are ephemeral; use the systemd/container path.
4. **Container isolation** — no Docker socket; `Executor` is the seam for a container driver.
5. **Search backend** — no general web search API; `KAIRO_SEARCH_URL` (SearXNG) enables
   reliable research; the DuckDuckGo HTML fallback is best-effort and reports failure.

## 9. Next implementation tasks

1. Place a GGUF in `models/` (owner decision: Qwen3-1.7B-Instruct Q4_K_M), press Rescan,
   run Verify, and record the measured throughput and probe results in this document.
2. Multi-turn project state and plan history surfaced in the UI.
3. Repair loop with diff preview + automatic rollback on regression.
4. Docker/Podman `Executor` driver when a socket exists.
5. Loss-curve chart and checkpoint rollback in the Lab view.
6. Retrieval upgrade behind the existing memory interface.

## 10. Reproduce from scratch

```bash
make setup          # venv + deps
make corpus         # deterministic corpus (sha256 in corpus/manifest.json)
make train          # 900 steps, ~5 min, writes models/nano-1/
make test           # 97 passed
make eval           # stores a benchmark row
make run            # http://localhost:8000  (key printed on first boot)
```
