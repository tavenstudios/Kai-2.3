# Environment capability report — KAIRO 7.1

Measured, not assumed. Every figure below was produced by a command in this sandbox
on 2026-12-27 (UTC). Re-run `make audit` to reproduce.

## 1. Compute

| Resource | Measured value | Command |
|---|---|---|
| CPU | 2 vCPU · Intel Xeon @ 2.60 GHz (2 threads/core) | `nproc`, `lscpu` |
| RAM | 3.8 GiB total, **0 B swap** | `free -h` |
| Disk | 21 GB total, ~20 GB free on `/` | `df -h` |
| GPU | **None** — no `nvidia-smi`, no `/dev/nvidia*` | `nvidia-smi`, `ls /dev/nvidia*` |
| Container/VM | Sandbox with ephemeral process lifetime; no Docker socket | `which docker` → missing |

**Consequence:** CPU-only inference. Any resident model must fit in ~3 GiB alongside
KAIRO (≈0.3 GiB), preview servers (≈0.1 GiB each) and page cache.

## 2. Toolchain

| Tool | Version / status |
|---|---|
| Python | 3.11.2 (`/usr/bin/python3`), venv + pip 23.0.1 |
| Node.js | 22.22.3, npm 10.9.8 |
| Compilers | gcc, g++, make present; **cmake and cargo missing** |
| SQLite | Python `sqlite3` module present; CLI binary absent |
| Docker / Podman | **not available** |

`cmake`/`cargo` missing means a from-source build of llama.cpp is not possible here;
`llama-cpp-python` would need to come from PyPI wheels on a machine that has them.

## 3. Network reachability (the decisive constraint)

| Host | HTTP status | Meaning |
|---|---|---|
| `pypi.org` | 200 | Python packages installable ✅ |
| `registry.npmjs.org` | 200 | npm packages installable ✅ |
| `github.com` (source, git) | 200 | repository clone/commit/push works ✅ |
| `codeload.github.com` | 200 | source tarballs work ✅ |
| `huggingface.co` | **000 (blocked)** | **no model weights** ❌ |
| `cdn-lfs.huggingface.co` | **000 (blocked)** | no LFS weights ❌ |
| `objects.githubusercontent.com` | **000 (blocked)** | no GitHub release assets ❌ |

Empirical consequence: the sandbox can fetch *code* but **cannot obtain any pretrained
model weights**. Every proposed GGUF/safetensors download fails at the transport layer.
This is why KAIRO ships a trained-in-repo model plus GGUF/endpoint adapters rather than
a downloaded LLM. It is an infrastructure fact, not an architectural preference.

## 4. What can be executed

| Capability | Feasible here? | Notes |
|---|---|---|
| HTTP server on `0.0.0.0:8000` (preview-visible) | ✅ | KAIRO binds 0.0.0.0 |
| Child dev servers on assigned ports | ✅ | proxied through KAIRO's origin |
| Subprocesses with rlimits | ✅ | `RLIMIT_AS/CPU/FSIZE/NOFILE/NPROC` |
| NumPy transformer train + inference | ✅ | ~0.3 s/step at 1.07M params, batch 6 |
| PyTorch CUDA training | ❌ | no GPU; CUDA wheels pointless |
| PyTorch CPU training of ≥1B models | ❌ | >3 GiB resident + impractical wall-clock |
| llama.cpp in-process | ⚠️ | package installable, **weights unavailable** |
| Long-lived background jobs | ⚠️ | process-scoped; not durable across sandbox restarts |

## 5. Storage & persistence

* `data/`, `models/`, `projects/`, `exports/`, `logs/` are **gitignored** and regenerable.
* Model checkpoints (~4 MB) live in `models/nano-1/`; `.gguf` files are ignored by design.
* The `.venv` and `node_modules` are excluded from snapshots → `make setup` must be
  re-run after a cold start.
* The SQLite database (`data/kairo.db`) holds users, conversations, memories, plans and
  benchmark results — portable, single file, no external service.

## 6. Measured KAIRO footprint

| Component | Resident memory (measured) |
|---|---|
| NumPy training, 1.07M params, batch 8 | 1,326 MiB peak |
| NumPy training, same, batch 4 | 697 MiB peak |
| KAIRO API server (uvicorn, idle) | ~120 MiB |
| Static preview server (`http.server`) | ~15 MiB |
| Nano model at inference | ~40 MiB |

The first training attempt (batch 8, 1200 steps) was **OOM-killed by the kernel at step
~100**. The fix was measured, not guessed: batch 6 + periodic `gc` + `ulimit -v
1600000`, which completes 900 steps inside the envelope. This is recorded because it is
exactly the kind of failure a system must report rather than hide.

## 7. Deployment options

| Option | Verdict |
|---|---|
| This sandbox as a long-lived server | ✅ works; ephemeral process lifetime |
| Container (Dockerfile provided) | ✅ on a host with Docker |
| Free-tier PaaS | ⚠️ CPU/RAM tiers usually <1 GiB — insufficient for any capable model |
| GPU host (rented/owned) | ✅ recommended for real intelligence; see MODEL_SELECTION |

**No unlimited free GPU or storage is assumed anywhere in this project.**
