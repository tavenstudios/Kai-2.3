# KAIRO 7.1

**Autonomous Intelligence System**
Created by **TAVEN STUDIOS** · CEO: **Vaishnav Gupta** and the TAVEN STUDIOS team.

KAIRO is an independently engineered, self-hosted AI agent platform. It takes ordinary
language and produces working software: it scaffolds projects, writes and edits code,
executes it in a jailed sandbox, runs the tests, repairs what it can, starts a real
server, and shows you the running application in a live preview — then tells you exactly
what it verified and what it could not.

Nothing in the interface is decorative. Every control is wired to a real API route, and
every claim of success passes a verification step that inspects the filesystem, the
process table or the exit code of a real command.

---

## 1. What actually works today (verified)

| Capability | Status | Evidence |
|---|---|---|
| Real transformer inference (own weights, CPU, NumPy) | ✅ working | `kairo/core/nano.py`; gradient-checked against finite differences (`tests/test_core_autograd.py`) |
| Streaming token output over SSE | ✅ working | `/api/chat`, exercised by `test_agent_turn_streams_and_reports_verification` |
| Byte-level BPE tokenizer, trained in-repo | ✅ working | `kairo/core/tokenizer.py`, lossless round-trip tests |
| Model registry with swappable providers | ✅ working | nano / GGUF / OpenAI-compatible adapters, `/api/models` |
| Agent runtime with 25 real tools | ✅ working | `kairo/runtime/tools/`, `/api/tools` |
| Builds a real project from a sentence | ✅ working | static site, FastAPI service, Python CLI, HTML5 game, data report |
| Executes & tests that project | ✅ working | `test_run` runs the stack's own verification command |
| Live preview engine (real server + proxy) | ✅ working | `kairo/runtime/preview.py`; preview only reported live once the port accepts connections |
| Sandboxed code execution | ✅ working | workspace jail + rlimits + timeout + env sanitisation |
| Multi-step planning with checkpoints | ✅ working | `kairo/brain/planner.py`, `executor.py`; plans persisted in SQLite |
| Honest verification / failure reporting | ✅ working | `kairo/brain/verifier.py`; refused-success path is tested |
| Human approval for consequential actions | ✅ working | `kairo/brain/approvals.py`, blocking with deny-on-timeout |
| Long-term memory with deletion & secret rejection | ✅ working | `kairo/memory/`, `/api/memory` |
| Training pipeline (full + LoRA), checkpoints, refusal to overwrite a better model | ✅ working | `kairo/lab/train.py`, real run in `data/run_*.json` |
| Evaluation suite with persisted, tier-aware results | ✅ working | `kairo/lab/eval.py`, `/api/lab/eval` |
| Token auth, rate limiting, audit log, ownership checks | ✅ working | `kairo/api/auth.py`, `tests/test_memory_and_api.py` |
| Mobile-first product UI | ✅ working | `web/` (no build step) |

**Honest limits — read these:**

1. **The in-sandbox language model is demo-tier.** It is a ~1.07M-parameter transformer
   trained from scratch inside this repository on a project-authored corpus. It proves
   the inference, tokenisation, streaming, checkpointing, LoRA and evaluation pipelines
   end to end. It is **not** instruction-capable, and KAIRO never presents it as such:
   the UI shows a `demo` badge and the API returns a notice on every chat turn.
2. **Real instruction-following requires attached weights** (a GGUF in `models/`) or a
   self-hosted OpenAI-compatible endpoint. This preview sandbox has **no GPU, 3.8 GiB
   RAM, and no reachable weight host** (HuggingFace and GitHub release assets are
   blocked), so no third-party weights could be downloaded here. The adapters are
   implemented, tested for their failure modes, and activate with zero code changes —
   see [docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md).
3. **Sandboxing is process-level, not a VM.** Workspace jail + POSIX rlimits + timeouts
   + environment scrubbing. That is a real boundary against a misbehaving agent, not a
   defence against a determined kernel exploit. See [docs/SECURITY.md](docs/SECURITY.md).

---

## 2. Quick start

```bash
git clone <this repo> && cd Kai-2.3
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make run                     # http://localhost:8000
```

On first boot KAIRO creates the owner account and prints its API key once:

```
data/bootstrap_key.txt      # mode 0600 — never commit this
```

Open the UI, paste the key, and build something:

> *"Make a playable browser game and start the preview."*

KAIRO will scaffold the project, run its tests, execute the entry point, start a server
on an assigned port, verify the port is live, and attach the preview.

Train the in-repo model (optional, ~5 minutes on 2 vCPU):

```bash
make train                   # python -m kairo.lab.train --preset nano-1 --steps 900
make eval                    # python -m kairo.lab.eval --suite core
```

---

## 3. Attach a stronger model

**A. Local GGUF (offline, no vendor):**

```bash
pip install llama-cpp-python
cp Qwen2.5-1.5B-Instruct-Q4_K_M.gguf models/
make run
```

KAIRO discovers `models/*.gguf` at boot and registers it as a capable-tier provider.
On this hardware class, **1.5B Q4_K_M is the safe ceiling** (~1.2 GiB resident);
3B Q4 fits only if you run nothing else; 7B does not fit. The measured fit table is in
[docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md).

**B. Self-hosted endpoint (hardware you control):**

```bash
KAIRO_OPENAI_URL=http://your-gpu-box:8000/v1 \
KAIRO_OPENAI_MODEL=qwen2.5-7b-instruct \
KAIRO_OPENAI_KEY=optional \
make run
```

Works with vLLM, SGLang, llama.cpp's server, TGI's OpenAI shim or Ollama. No proprietary
AI API is required by any part of KAIRO.

---

## 4. Architecture at a glance

```
Browser (mobile-first SPA, no build step)
   │  SSE + REST
FastAPI  ── auth · rate limit · audit · preview reverse-proxy
   │
Orchestrator ── intent → planner → executor → verifier
   │                 │            │
   │                 │            └── 25 tools: fs · python · shell · tests · scaffold
   │                 │                preview · git · research · docs · packages
   │                 └── checkpoints in SQLite, cancel + repair loops
   │
Model registry ── nano (NumPy, in-repo) · GGUF (llama.cpp) · OpenAI-compatible
   │
Learning Lab ── corpus → dataset validation → tokenizer → training → eval → benchmarks
```

Full detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 5. Repository layout

```
kairo/
  core/      autograd · nano transformer · tokenizer · providers · registry
  brain/     intent · planner · executor · verifier · approvals · orchestrator
  runtime/   sandbox · preview engine · templates · tools/
  memory/    SQLite store · hashed-feature embeddings
  lab/       corpus · dataset · train · eval
  api/       FastAPI app · auth · rate limiting
web/         index.html · styles.css · app.js
tests/       97 tests (see DEVELOPMENT_STATUS.md)
docs/        architecture · security · model selection · API · roadmap · environment
corpus/      training corpus + provenance manifest
```

## 6. Tests

```bash
make test
# 97 passed in ~4s
```

The suite covers gradient correctness, tokenizer fidelity, sandbox escape attempts,
destructive-command gating, tool behaviour, plan validity, dependency ordering,
cancellation, denied approvals, memory isolation and secret rejection, API auth and
ownership, dataset validation and the evaluation suite itself.

## 7. Licence note

The original code in this repository is the project owner's to license — no licence
file is included because that is the owner's decision. KAIRO ships **no third-party
model weights**. Any GGUF or endpoint you attach remains under its own upstream licence
and attribution requirements, which KAIRO preserves and displays in the model registry.

---

*KAIRO 7.1 · Created by TAVEN STUDIOS · CEO: Vaishnav Gupta and the TAVEN STUDIOS team.*
