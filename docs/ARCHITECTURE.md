# KAIRO 7.1 — Architecture

## 1. Design goals and their consequences

| Goal | Architectural consequence |
|---|---|
| Independence from proprietary AI APIs | every intelligence path goes through a `Provider` interface; three implementations (in-repo NumPy transformer, GGUF/llama.cpp, OpenAI-compatible self-hosted) |
| "Build things, not talk about them" | a tool-execution runtime is the centre of the system; the chat layer is a thin shell over it |
| Never fabricate results | verification inspects the filesystem/process table/exit codes; failures are surfaced verbatim |
| Honest capability reporting | models carry a `tier`; every capability check is measured and persisted |
| Reproducibility | single venv, pip-only deps, seeded corpus, recorded manifests, no external services |
| Human authority over consequences | a blocking approval broker mediates destructive/publishing actions |

## 2. Component diagram

```
                        ┌──────────────────────────────────────────┐
   mobile-first SPA ───▶│ FastAPI  (kairo/api/app.py)              │
   (web/, no build)     │  auth · rate limit · CSRF-ish same-origin│
                        │  SSE streaming · preview reverse-proxy   │
                        └───────────────┬──────────────────────────┘
                                        │
                        ┌───────────────▼──────────────────────────┐
                        │ Orchestrator (brain/orchestrator.py)     │
                        │  chat mode │ agent mode                  │
                        └───┬───────────────────┬──────────────────┘
             intent+memory  │                   │ plan
                        ┌───▼──────┐   ┌────────▼─────────┐  ┌───────────────┐
                        │ intent.py│   │ planner.py       │  │ verifier.py   │
                        │ regex +  │   │ heuristic recipe │  │ FS/proc/exit  │
                        │ model    │   │ + model plan     │  │ evidence      │
                        └──────────┘   └────────┬─────────┘  └───────▲───────┘
                                                │                    │
                                       ┌────────▼─────────┐          │
                                       │ executor.py      │──────────┘
                                       │ deps · retries · │
                                       │ repair · cancel  │
                                       └────────┬─────────┘
                                                │ ToolContext
                     ┌──────────────────────────▼───────────────────────────┐
                     │ 25 tools (runtime/tools/*)                           │
                     │ fs · python_run · shell_run · test_run · scaffold ·   │
                     │ preview · git · web · docs · packages                 │
                     └───────┬───────────────────┬──────────────────────────┘
                             │                   │
                   ┌─────────▼──────┐   ┌────────▼─────────┐   ┌──────────────┐
                   │ sandbox.py     │   │ preview.py       │   │ approvals.py │
                   │ jail+rlimits   │   │ servers + proxy  │   │ blocking gate│
                   └────────────────┘   └──────────────────┘   └──────────────┘

   intelligence:  core/registry.py ─┬─ nano_provider (NumPy transformer, demo tier)
                                    ├─ gguf (llama.cpp, local weights)
                                    └─ openai_compat (vLLM/Ollama/SGLang/TGI)

   state:  memory/store.py (SQLite WAL): users · conversations · messages · memories
           · prefs · projects · plans · benchmarks · events
   lab:    lab/corpus.py → lab/dataset.py → lab/train.py → lab/eval.py → benchmarks
```

## 3. Request lifecycle (agent mode)

1. **POST /api/chat** with `mode=agent`. Auth, rate limit, conversation ownership check.
2. If no project is attached, one is created and a workspace (jailed directory) is made.
3. **Intent detection** — deterministic regex scoring across 9 intents, with project-kind
   hints and constraint extraction. Runs on a worker thread.
4. **Planning** — `heuristic_plan` returns a recipe of tool steps with dependencies.
   If a *capable* model is active, `model_plan` additionally asks it for JSON, validates
   (unknown tools, forward dependencies, arg types) and falls back on any defect. The
   plan records its `source` so the UI can label provenance truthfully.
5. **Execution** — steps run in dependency order. Each step: validate args → resolve
   data flow from earlier results (e.g. search → fetch URL) → invoke tool with a hard
   wall-clock cap → on failure, a bounded repair loop (install a missing module, apply a
   model-authored patch if a capable model is present, otherwise report).
6. **Checkpointing** — the plan is persisted to SQLite before and after execution, so an
   interrupted turn leaves a resumable record rather than a void.
7. **Verification** — checks are computed from reality: non-empty artifacts, preview port
   accepting connections, test exit codes, absence of failed steps.
8. **Reporting** — a deterministic summary of verified facts, optionally rewritten by a
   capable model *from that evidence only*, then streamed to the SPA.

Every stage emits SSE events (`plan`, `step_start`, `step_done`, `repair`, `exec`,
`preview`, `approval_required`, `verification`, `final`), which is what the Run panel
renders.

## 4. Why a hand-rolled NumPy transformer

The sandbox has no GPU and cannot fetch CUDA wheels; PyTorch CPU would add ~900 MB and
still have no weights to load. A ~250-line reverse-mode autograd engine plus a 1M-param
decoder-only transformer (pre-LN, causal MHA, GELU MLP, tied embeddings) is:

* **verifiable** — gradients are checked against finite differences over *all* parameters
  in CI (`tests/test_core_autograd.py`),
* **sufficient** to prove inference, streaming, tokenisation, checkpointing, LoRA and the
  evaluation harness end to end,
* **honest** — it is labelled `demo` tier everywhere, because a 1M-param model trained on
  0.6 MB of text is not an assistant and KAIRO will not say it is.

## 5. Tool contract

```python
class Tool:
    name, description, category      # discovery + prompt catalogue
    danger: "safe" | "consequential" # approval routing
    params: dict[str, str]           # validated against caller args
    max_seconds: int                 # enforced by the executor
    def run(self, ctx: ToolContext, **kwargs) -> ToolResult
```

`ToolResult` carries `ok`, human-readable `output` (what the model and user see),
structured `data`, `artifacts` and `error`. Tools never raise into the runtime: the
registry converts any exception into a failed result with the original message, and the
executor records it. A crashed tool can never look like a success.

## 6. Preview engine

A project's run command is rewritten so the assigned port and `0.0.0.0` binding win
(npm/vite/uvicorn/streamlit/flask/http.server are handled explicitly). The child process
runs in its own session with a pinned interpreter on `PATH`. Readiness is a TCP connect
to the port — nothing is called "running" before that succeeds. The browser reaches the
app through `GET /api/preview/{project}/{path}` on KAIRO's own origin, which strips
`X-Frame-Options`/CSP from the upstream response and rewrites root-absolute asset paths,
so previews embed correctly inside the platform's single-origin HTTPS preview domain.

## 7. Memory model

* SQLite (WAL) in `data/kairo.db`, one file, no service to run.
* Retrieval: hashed feature embedding (unigrams + bigrams + char trigrams, light suffix
  stripping, 512-d, L2-normalised) with cosine ranking. **This is a lexical baseline, not
  a neural encoder**, and is documented as such; the upgrade path is a hosted sentence
  encoder behind the same interface.
* Isolation: every row is scoped by `user_id`; every read filters on it. Cross-user
  retrieval is tested to return nothing.
* Secrets: `looks_secret()` rejects credentials before storage; message writes are
  redacted through the same patterns used by the logger.

## 8. Failure philosophy

| Failure | Behaviour |
|---|---|
| Tool crashes | converted to `ok=false` with the original exception text |
| Test fails | step marked failed, repair attempted, verification refuses success |
| Preview never binds | status `failed` + the tail of the real server log |
| Model unavailable | registry falls back, tier downgrades, UI shows the demo badge |
| Model misplans | schema validation rejects the plan, recipe plan used, note recorded |
| Approval denied/timeout | action denied (never silently allowed), reason logged |
| Training OOM | process dies, checkpoint untouched, run recorded as failed |
| Worse fine-tune | checkpoint is **not** overwritten (val-loss comparison) |

## 9. Extension points

* **New model** → implement `Provider` (or drop a GGUF); no other code changes.
* **New project type** → add a builder to `runtime/templates.py` + `KINDS`/`ALIASES`.
* **New tool** → subclass `Tool`, `register()` it; the planner prompt and UI pick it up
  automatically.
* **New intent** → add patterns in `brain/intent.py` + a recipe in `brain/planner.py`.
* **Docker/VM isolation** → the `Executor.run` boundary is the only place processes are
  spawned; a container driver can be substituted without touching tools.
