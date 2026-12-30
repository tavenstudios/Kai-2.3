# Foundation model selection — evidence and decision

**Question:** which open-weight model should KAIRO 7.1 run as its primary intelligence,
given the *actual* preview sandbox (2 vCPU, 3.8 GiB RAM, no GPU, no weight host
reachable)?

**Answer:** on this sandbox, **no third-party model can be run at all** — not because of
size alone, but because **no weight host is reachable** (see §2). The strongest model
that fits the hardware *and* the network policy is therefore **KAIRO's own trained
checkpoint** (~1.07 M params, demo tier), with a documented drop-in path for
**Qwen3.5-2B-Instruct Q4_K_M** (Apache-2.0, ~1.40 GB) the moment weights can be placed
on disk.

This document gives the numbers behind that sentence and the exact re-measurement
protocol. Vendor and third-party figures are cited; every figure marked **measured** was
produced in this sandbox by KAIRO's own tooling.

---

## 1. Hard constraints (measured — see ENVIRONMENT_REPORT.md)

| Constraint | Value | Consequence |
|---|---|---|
| RAM | 3.8 GiB total, **0 swap** | resident model ≤ ~2.2 GiB to leave room for KAIRO (~0.3 GiB) + previews |
| CPU | 2 vCPU Xeon @2.6 GHz, AVX2 | decode is memory-bandwidth-bound; expect single-digit tok/s for 2B |
| GPU | none | no CUDA path, no batching headroom |
| Disk | ~20 GB free | a 1.4 GB GGUF is fine; multiple 8B files are not |
| Persistence | process-scoped | a long-lived inference server must be supervised |

## 2. The blocker that decides everything

Empirical reachability probe (`curl -s -o /dev/null -w '%{http_code}'`):

```
pypi.org                        200      registry.npmjs.org      200
github.com                      200      codeload.github.com     200
huggingface.co                  000  <-- blocked
cdn-lfs.huggingface.co          000  <-- blocked
objects.githubusercontent.com   000  <-- blocked (release assets)
```

`git clone` of a weights repository fails (`Repository not found`), and a GitHub release
asset download returns `302 → 0 bytes`. **There is no permitted path to obtain
pretrained weights in this sandbox.** Any claim that KAIRO "downloaded and ran Qwen"
here would be false, so KAIRO does not make it.

## 3. Candidate survey (open-weight, instruction-tuned, small)

Figures below are vendor/third-party reported for the Dec-2026 state of the field;
re-verify against the model card before deployment.

| Model | Params | Q4_K_M file | Licence | Context | Tool calling | Verdict for 3.8 GiB / 2 vCPU |
|---|---|---|---|---|---|---|
| **Qwen3.5-0.8B** | 0.9 B | ~0.58 GB | Apache-2.0 | 262K | yes | ✅ safest floor, highest tok/s |
| **Qwen3.5-2B** | 2.27 B | 1.23–1.40 GB | Apache-2.0 | 262K | yes (BFCL v4 43.6) | ⚠️ IFEval 78.6, but **plan for ~3.5 GB resident** (Unsloth) — does not fit beside KAIRO here |
| Qwen3-1.7B | 1.7 B | ~1.4 GB | Apache-2.0 | 32K | yes | ✅ same footprint, older generation |
| Qwen3-0.6B | 0.6 B | ~0.46 GB | Apache-2.0 | 32K | yes | ✅ ultra-light fallback |
| SmolLM3-3B | 3.1 B | ~1.92 GB | Apache-2.0 | 64K | yes (hermes) | ⚠️ RSS ≈ 3.6 GB — does not fit beside KAIRO |
| Ministral 3 3B | 3.8 B | ~2.15 GB | Apache-2.0 | 256K | yes | ⚠️ too large resident |
| Granite 4.2 3B | 3.7 B | ~2.17 GB | Apache-2.0 | 128K | yes (IFEval 82.3, BFCL v3 60.8) | ⚠️ too large resident, but the best 3B instruction-follower on paper |
| Phi-4-mini-instruct | 3.8 B | ~2.3 GB | MIT | 128K | dedicated format | ⚠️ too large resident |
| Llama 3.2 1B / 3B | 1.2 / 3.2 B | 0.8 / 2.0 GB | **Llama 3.2 Community Licence** | 128K | retrieval-oriented | ⚠️ 3B too large; licence is not OSI and adds usage conditions |
| Qwen3.5-4B | 4.7 B | ~3.1 GB | Apache-2.0 | 262K | yes | ❌ exceeds RAM budget |
| Any 7–8B | 7–8 B | 4.4–5.2 GB | varies | — | — | ❌ impossible here |

Sources: [Best Small Language Models 2026](https://vdf.ai/blog/best-small-language-models/),
[measured sub-3B benchmarks on old hardware](https://insiderllm.com/guides/best-models-under-3b-parameters/),
[Qwen3 technical report (dense sizes, Apache-2.0)](https://arxiv.org/html/2505.09388v1),
[Qwen3 local VRAM/GGUF sizing](https://www.spheron.network/blog/run-qwen3-locally-gpu-requirements-2026/).

### Why not simply "the biggest that loads"

A 3B Q4 model *can* be mmap'd into 3.8 GiB, but KAIRO is a **multi-process system**: the
API server, a preview dev server per project, and the tool subprocesses all need memory.
Measured third-party RSS for a 3B Q4 model is ~3.6 GB — that leaves nothing and the
kernel's OOM killer (which already killed one of KAIRO's training runs, §6) would decide
which component dies. Choosing the largest loadable model would therefore *reduce*
reliability, which the engineering principles rank below capability but above
appearance. 2B at ~2.1 GB RSS leaves ~1.7 GiB of headroom.

### Why not "the smallest that works"

A 0.6B model cannot plan multi-step work or write non-trivial code. KAIRO's agent runtime
is model-independent by design, so a tiny model makes KAIRO *slower and dumber per turn*
without making it *more reliable*. The recommendation is therefore 2B, with 0.8B as the
explicit floor.

## 4. Memory arithmetic (how the table was derived)

```
weights_bytes ≈ params × bits_per_weight / 8
KV cache ≈ 2 × layers × kv_heads × head_dim × ctx × bytes_per_elem
resident ≈ weights + KV + runtime overhead (~0.25 GB) + allocator fragmentation (~10%)
```

Qwen3.5-2B style geometry (28 layers, 8 KV heads, head_dim 128, fp16 KV, 4 K ctx):

```
KV  ≈ 2 × 28 × 8 × 128 × 4096 × 2 B ≈ 117 MB
res ≈ 1.40 GB + 0.12 GB + 0.25 GB + 0.15 GB ≈ 1.9 GB   (third-party measured ≈ 2.1 GB ✓)
```

3B class: `≈ 2.15 + 0.16 + 0.25 + 0.25 ≈ 2.8 GB` minimum, ~3.6 GB measured under load →
rejected.

Throughput sanity check: decode at 2 vCPU is bandwidth-bound; ~6 GFLOPS/thread
effective × 2 = 12 GFLOPS, and 2·params FLOPs per token ⇒ 2B ≈ 4 GFLOP/token ⇒
theoretical ceiling ~3 tok/s, realistically **2–5 tok/s**; 0.8B ≈ **10–30 tok/s**.
These are estimates and are labelled as such — `make eval` measures the real number
(see §7) because estimates are not evidence.

## 5. Fine-tuning feasibility on this hardware

| Target | Method | Feasible in sandbox? | Evidence |
|---|---|---|---|
| KAIRO nano (~1.07 M) | full fine-tune | ✅ yes | **measured**: 900 steps in ~5 min, batch 6, 1.1 GiB peak, val loss 7.64 → ~2.9 |
| KAIRO nano | LoRA (rank 8, 16 adapters) | ✅ yes | `--mode lora` path + gradient tests |
| 0.6–0.8B | QLoRA | ❌ not practical | 4-bit base 0.6 GB + activations; days/epoch on 2 vCPU |
| 1.5–2B | LoRA/QLoRA | ❌ not practical | weights/optimiser states exceed RAM; fp32 LoRA needs ~8 GB |
| 3B+ | any | ❌ impossible | exceeds RAM outright |
| any ≥1.5B on a 16–24 GB GPU | QLoRA | ✅ recommended | `requirements.txt` documents torch/peft path |

KAIRO therefore trains what it can train here, and refuses to pretend a 2B LoRA run
exists.

## 6. What the sandbox actually runs (measured)

| Metric | Value |
|---|---|
| Model | KAIRO Nano-1, 1,069,824 params, 4 layers, d=128, 4 heads, ctx 128 |
| Training data | ~0.63 MB project-authored corpus (sha256 recorded in `corpus/manifest.json`) |
| Training | 900 steps, batch 6, AdamW, cosine LR, gradient clip 1.0 |
| Peak RSS | 1,326 MiB @ batch 8 → **OOM-killed**; 697 MiB @ batch 4; shipped run uses batch 6 + `ulimit -v` |
| Val loss | recorded in `models/nano-1/model.npz.json` (see DEVELOPMENT_STATUS.md) |
| Capability | **demo tier** — verifies the pipeline; not instruction-capable |

The OOM kill is documented deliberately: a system that hides a failed run cannot be
trusted about a successful one.

## 7. Re-measurement protocol (no capability is advertised untested)

```bash
make eval        # writes a benchmark row: model id + fingerprint + score + checks
```

`kairo/lab/eval.py` measures, per model:

* tokenizer round-trip fidelity,
* held-out bits/token (local models with exposed logits only),
* streaming behaviour, greedy determinism,
* generation throughput (tokens/second) — the number that decides if a model is usable,
* instruction-following probes (marked `not_applicable` for demo tier rather than faked),
* system-level checks that must hold regardless of model (planner integrity, sandbox
  containment, memory recall).

A benchmark row is the *only* thing that justifies changing the "capable" label.

## 8. Licensing and attribution

* KAIRO's own code and the Nano checkpoint: the owner's to license; no third-party
  weights are redistributed in this repository.
* Any GGUF you add stays under its upstream licence (Apache-2.0 for Qwen/SmolLM/Granite/
  Ministral/Gemma 4; Llama 3.2 Community Licence; MIT for Phi-4-mini). KAIRO's registry
  displays the declared licence and origin for every model and never strips notices.
* KAIRO never claims to have pretrained weights it did not train. `ModelInfo.origin`
  distinguishes "trained in-repo" from "locally supplied GGUF" in the API and the UI.

## 9. Decision (superseded — see §10)

> The 2B figure below assumed ~2.1 GB resident. Unsloth's published planning figure is
> **3.5 GB** for the 2B, and 2.3 GB-class servers land at 3.6–3.8 GB in independent
> tests. On a 3.9 GiB host that leaves nothing for KAIRO, previews or the OS, so the
> 2B is a host-machine option, not an in-sandbox one. §10 records the current decision.


1. **Ship** the in-repo Nano model as the default, labelled demo tier, so KAIRO is
   functional and honest with zero external dependencies.
2. **Wire** GGUF and OpenAI-compatible providers, tested, so attaching real weights is a
   file-drop or one environment variable.
3. **Recommend** **Qwen3.5-2B-Instruct Q4_K_M** (Apache-2.0, ~1.40 GB) as the primary
   target for this hardware class, with **Qwen3.5-0.8B** as the safe floor and
   **Qwen3-1.7B** as the conservative alternative. Upgrade to a 7–8B model (or a
   self-hosted 32B endpoint) as soon as a GPU host with ≥16 GB VRAM exists.
4. **Re-measure** before advertising. The tier badge in the UI is data, not marketing.

---

## 10. Revised decision — 2026-12-30 (current)

Owner directive: **balanced** — maximise usefulness per megabyte, not headline quality,
on a host with 3.9 GiB RAM and 2 vCPU.

**Primary target: Qwen3-1.7B-Instruct (Q4_K_M, ~1.0–1.4 GB, Apache-2.0).**
Published instruction-following: IFEval ≈ 72.5–74.2, with real tool-calling support and a
32 K window. It is the largest model whose planning figure (≈1.4–1.8 GB by KAIRO's own
estimate: `weights × 1.05 + KV + 300 MiB`) leaves usable headroom beside the runtime and
preview servers.

**Safe fallback: Qwen3.5-0.8B-Instruct Q4_K_M (~0.5 GB, IFEval 44–52).** Fits with room
to spare; weaker on arithmetic and strict formatting, which the probe battery measures
rather than assumes.

**Rejected for this host:** Qwen3.5-2B (3.5 GB planned), SmolLM3-3B (≈3.7 GB),
Qwen3.5-4B and above. Not because they are worse models — they are better — but because
they cannot be resident next to KAIRO without swapping, and this host has no swap.

**Throughput expectation, stated before measuring:** a 1–2 B Q4 model on 2 vCPU decodes
at roughly 4–7 tok/s (memory-bandwidth bound). That is usable for chat turns and unusable
for bulk generation; the number will be published from the verification run, not guessed.

**Enforcement in code:** `kairo/core/gguf.py::admission()` refuses any file whose estimate
exceeds 85 % of `MemAvailable`, printing the arithmetic instead of being OOM-killed, and
the tier stays `unverified` until `kairo/lab/verify.py` records a passing verdict.
