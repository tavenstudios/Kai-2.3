# KAIRO 7.1 HTTP API

Base URL: `http://<host>:8000`. All `/api/*` routes except `/api/health` and
`/api/auth/login` require authentication.

```bash
# Bearer key (programmatic)
curl -H "Authorization: Bearer $KAIRO_KEY" http://localhost:8000/api/session

# Or exchange the key for a session cookie (what the UI does)
# The same session token also works as a bearer credential — no cookies needed:
curl -s -X POST http://localhost:8000/api/auth/login -d '{"api_key":"..."}' \
  -H 'content-type: application/json' | jq -r .token       # → export as TOKEN
curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/api/session

curl -c jar -X POST http://localhost:8000/api/auth/login \
     -H 'content-type: application/json' -d "{\"api_key\":\"$KAIRO_KEY\"}"
```

## Identity & system

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | public liveness + product identity + active model |
| POST | `/api/auth/login` | key → HttpOnly session cookie **and** `{token}` in the body (bearer fallback for iframes / strict privacy modes) |
| POST | `/api/auth/logout` | invalidate session |
| GET | `/api/session` | user, product identity, models, tier, limits, tool count |
| GET | `/api/system` | CPU/RAM/disk/GPU, runtime, optional deps, network policy, previews |
| GET | `/api/audit?lines=100` | audit trail (owner only) |

## Models

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/models` | registry: every provider with tier, licence, origin, availability |
| GET | `/api/models/health?model_id=&force=` | live health probe |
| POST | `/api/models/active?model_id=` | switch the active model |

## Conversations & turns

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/conversations` | list |
| POST | `/api/conversations` | `{title?, project_id?}` |
| GET | `/api/conversations/{id}/messages` | history |
| PATCH | `/api/conversations/{id}?title=` | rename |
| DELETE | `/api/conversations/{id}` | delete |
| POST | `/api/chat` | **SSE stream**, see below |
| POST | `/api/chat/cancel?conversation_id=` | cancel an in-flight turn |

### `POST /api/chat`

```json
{"conversation_id": "cnv_…", "text": "Build me a playable game",
 "mode": "agent", "project_id": "", "model_id": ""}
```

`mode=agent` executes real tools; `mode=chat` answers from the model plus memory.
If `project_id` is empty in agent mode, KAIRO creates one.

Response is `text/event-stream`. Frame types:

| type | payload |
|---|---|
| `open` | handshake |
| `intent` | detected intent, project kind, constraints |
| `model` | active model descriptor |
| `notice` | `{level, message}` — honest caveats (e.g. demo tier) |
| `memory` | recalled memory items with scores |
| `token` | `{text}` incremental output |
| `plan` | full plan (steps, dependencies, `source`) |
| `step_start` / `step_done` | `{id, title, tool, ok, output, artifacts, progress}` |
| `exec` / `test` / `project` / `preview` | tool activity summaries |
| `repair` | diagnosis produced by the repair loop |
| `approval_required` | `{id, action, detail}` — resolve via `/api/approvals/{id}` |
| `plan_complete` | `{plan, verification, progress, elapsed}` |
| `verification` | `{state, summary, checks[{name, ok, detail}]}` |
| `final` | final text, plan, verification, preview URL |
| `error` / `cancelled` / `done` | terminal states |

Keep-alive comments (`: keep-alive`) are sent every second while a tool runs, so proxies
do not close idle connections.

## Models (intelligence layer)

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/models` | every model with tier, metadata read from its GGUF file, runtime support, verification history |
| POST | `/api/models/attach` | `{base_url, model_name, api_key?, label?, context?}` → attach an OpenAI-compatible endpoint at runtime (no restart) |
| POST | `/api/models/rescan` | re-scan `models/` and `uploads/` for GGUF files |
| POST | `/api/models/{id}/verify` | run the capability battery and store the verdict |
| GET | `/api/models/{id}/verification` | latest stored verdict, or `verified:false` |
| GET | `/api/models/health?model_id=&force=` | reachability **and** a generation probe, cached 20 s |
| POST | `/api/models/active?model_id=` | switch the active model |
| DELETE | `/api/models/{id}` | detach an attached endpoint (the in-repo checkpoint cannot be removed) |

Tier semantics — the only three values the API ever returns:

| Tier | Meaning |
|---|---|
| `demo` | the in-repo checkpoint; verifies the pipeline, is not instruction-capable |
| `unverified` | real weights or endpoint present, capability not yet measured |
| `capable` | passed the probe battery (`kairo/lab/verify.py`), verdict stored with fingerprint |

`verify` returns every probe's raw output, its grade, the reason, the throughput measured
during the run, and the model fingerprint the verdict applies to. A changed fingerprint
invalidates the stored verdict automatically.

## Projects, files, previews

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/projects` | list with kind, stack, file count, bytes, preview status |
| POST | `/api/projects` | `{name, kind?}` → creates workspace + README |
| GET | `/api/projects/{id}` | detail: meta, tree, bytes, preview, git flag |
| DELETE | `/api/projects/{id}` | **approval-gated** delete |
| GET | `/api/projects/{id}/file?path=` | read a file (jailed) |
| PUT | `/api/projects/{id}/file` | `{path, content}` write with backup |
| GET | `/api/projects/{id}/export` | ZIP download |
| POST | `/api/projects/{id}/preview/start` | `{command?}` → starts server, waits for the port |
| POST | `/api/projects/{id}/preview/stop` | stop |
| GET | `/api/projects/{id}/preview/status` | running/stopped/failed + port + uptime |
| GET | `/api/projects/{id}/preview/logs?lines=` | real server stdout/stderr |
| ANY | `/api/preview/{id}/{path}` | **reverse proxy** to the running app (frame-embeddable) |

## Tools, approvals, memory

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/tools` | 25 tools with schemas, danger level, categories |
| POST | `/api/tools/invoke` | `{tool, project_id, args}` — direct invocation (console/tests) |
| GET | `/api/approvals` | pending approvals for the caller |
| POST | `/api/approvals/{id}` | `{approved: bool}` |
| GET | `/api/memory?project_id=` | list memories |
| POST | `/api/memory` | `{content, kind, project_id?, pinned?}` — rejects secrets with 400 |
| PATCH | `/api/memory/{id}` | `{content?, pinned?}` |
| DELETE | `/api/memory/{id}` | delete one |
| DELETE | `/api/memory` | delete all for the caller |
| GET | `/api/memory/search?q=` | similarity search |
| POST | `/api/prefs` | `{key, value}` user preference (e.g. `response_style`) |

## Learning lab

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/lab/status` | checkpoint metadata, recent runs, benchmark history, corpus manifest |
| POST | `/api/lab/train` | `{preset, steps, mode}` → real subprocess training job |
| GET | `/api/lab/jobs/{job_id}` | job status + log tail |
| POST | `/api/lab/eval` | `{suite, model_id}` → runs the suite, persists the benchmark |
| GET | `/api/lab/benchmarks` | stored results with model id + configuration |

## Plans

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/plans` | recent plans with state (resume material) |
| GET | `/api/plans/{id}` | full plan spec, steps, verification |

## Error format

```json
{"detail": "human-readable reason"}
```

`401` unauthenticated · `403` approval denied · `404` unknown/foreign resource ·
`400` validation · `429` rate limited (`Retry-After`) · `500` internal (never masks a
tool failure — tool failures come back as `ok: false` results instead).
