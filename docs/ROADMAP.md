# KAIRO 7.1 — development roadmap and phase status

Phase numbering follows the project directive. Status is evidence-based: a phase is only
"done" when its acceptance criteria are executable in this repository.

## Phase 1 — Research and foundation ✅ done

* Environment audited with measurements (`docs/ENVIRONMENT_REPORT.md`).
* Weight-host reachability probed; the blocker recorded rather than worked around.
* Model landscape surveyed with sizes, licences and a measured fit table
  (`docs/MODEL_SELECTION.md`).
* Repository structure, config, logging and audit trail established.

**Acceptance:** audit report exists with real figures; model choice justified with
numbers. ✔

## Phase 2 — Working intelligence ✅ done (with the documented tier caveat)

* Reverse-mode autograd + decoder-only transformer implemented in NumPy; gradients
  verified against finite differences for **every** parameter.
* Byte-level BPE tokenizer trained in-repo; lossless round-trip tests.
* Streaming inference, generation config, model registry, model switching, health checks,
  error handling.
* Three providers: in-repo Nano (demo tier), GGUF/llama.cpp, OpenAI-compatible
  (vLLM/Ollama/SGLang/TGI).

**Acceptance:** a real model loads and streams tokens through the product; the tier is
displayed honestly. ✔

## Phase 3 — Agent runtime ✅ done

* 25 registered tools with schemas, danger levels and limits.
* Dependency-aware plan execution, checkpoints in SQLite, cancellation, bounded repair,
  timeouts, resource limits, approval broker.
* Sandbox: workspace jail, rlimits, env scrubbing, destructive-command gating.

**Acceptance:** an end-to-end agent turn builds and runs software without human steps, and
refuses to claim success when verification fails. ✔ (`test_agent_turn_streams_and_reports_verification`)

## Phase 4 — Specialised capabilities ✅ done (shared infrastructure)

| Agent | Implementation | Verification |
|---|---|---|
| Coding | scaffold + `fs_write`/`fs_edit` + `test_run` + model patch path | build & test flows pass |
| Research | `web_search` + `web_fetch` (SSRF-guarded, untrusted-fenced) + `doc_write` | report artifact required by verifier |
| Browser | live preview + proxied interaction; no headless browser in this sandbox | preview liveness check |
| Analysis | `python_run` + `data_report` template + `doc_write` | report.html contains computed sections |
| Workflow | orchestrator + planner + resumable plans | plan persistence tested |

All agents share the same permission, logging and verification infrastructure by
construction (they are tools, not separate runtimes).

## Phase 5 — Learning laboratory ✅ done (scoped to feasible hardware)

* Corpus builder with provenance manifest and SHA-256.
* Dataset validation/cleaning (duplicates, control chars, secret redaction, size floors).
* Real training loop (AdamW, warmup + cosine decay, grad clipping), per-step metrics,
  atomic checkpoints, refusal to overwrite a better model.
* LoRA path on the in-repo model.
* Evaluation suite that persists results with model id + fingerprint; model-level checks
  marked `not_applicable` for demo tier instead of being faked.
* For ≥1.5B models: the torch/peft QLoRA path is documented as a GPU job, not simulated.

**Acceptance:** a training run exists with real logs and a checkpoint that measurably
improved val loss; benchmarks are stored. ✔

## Phase 6 — Interface ✅ done

Mobile-first premium dark UI (no build step): streaming chat, agent run panel with live
step status and progress, tool chips, approval cards, verification checklist, project
workspace (tree, editor, preview, logs, export), memory manager, learning-lab dashboard,
system panel, audit view. Every control calls a real endpoint.

**Acceptance:** no dead controls; tier and honesty notices visible in the product. ✔

## Phase 7 — Integration and reliability ⏳ in progress

Done: 97 automated tests; OOM failure diagnosed and fixed by measurement; several
runtime defects found by end-to-end testing and fixed (preexec `setsid` killing
subprocesses, login shell resetting `PATH`, port conflict in the FastAPI template,
brace-escaping bug in the data-report template, preview capacity handling).

Next: multi-turn agent conversations on a single project, per-project plan history in the
UI, load testing with several concurrent turns, structured retry budget per tool, and a
regression record for every capability claim.

## Phase 8 — Deployment ✅ documented, ⚠️ partial in this sandbox

Done: Dockerfile, systemd unit, Caddy/nginx SSE notes, first-run checklist, operations
runbook, backup/rotation procedures (`docs/DEPLOYMENT.md`).

Blocked here: durable hosting (the sandbox's process lifetime is ephemeral) and real
weights (no reachable weight host). Both are infrastructure gaps, stated plainly rather
than papered over.

## Next implementation tasks (priority order)

1. **Attach a real model** — Qwen3.5-2B Q4_KMM on any host that can fetch it, then run
   `make eval` and promote the tier badge only on measured evidence.
2. **Multi-turn project memory in agent mode** — carry the active project across turns;
   today each agent turn re-detects intent (it does reuse the project if selected).
3. **Repair quality** — extend the repair loop with a diff-preview + auto-rollback on
   regression, and richer diagnosis from preview logs.
4. **Container isolation driver** — implement `Executor` on Docker/Podman when a socket is
   available; keep the current rlimit path as the fallback.
5. **Neural retrieval upgrade** — swap the hashed-feature embedder for a hosted encoder
   behind the same interface once weights are servable.
6. **Training dashboard detail** — loss-curve chart from `metrics.jsonl`, checkpoint
   comparison table, one-click rollback to a previous checkpoint.
7. **Long-context handling** — chunked context assembly with retrieval for models with
   ≥32K windows; today the context builder is tail-based.
