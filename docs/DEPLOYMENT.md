# Deployment — KAIRO 7.1

## 1. Honest platform assessment

| Target | Verdict |
|---|---|
| This preview sandbox | ✅ runs (2 vCPU / 3.8 GiB). Process-lifetime is ephemeral; not a production host. |
| Any VPS with 2+ vCPU / 4+ GiB | ✅ recommended minimum. Attach a 0.8B–2B GGUF. |
| GPU host (≥16 GiB VRAM) | ✅ recommended for real intelligence: serve 7B–32B via vLLM and point KAIRO at it. |
| Free PaaS tiers (<1 GiB RAM) | ❌ KAIRO plus any model will not fit. Do not promise it. |
| Serverless (cold-start) | ❌ incompatible with long-running previews and training jobs. |

## 2. Local / VPS (systemd)

```bash
git clone <repo> /opt/kairo && cd /opt/kairo
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp env.example .env && edit .env           # set KAIRO_API_KEY for non-interactive boot
```

`/etc/systemd/system/kairo.service`:

```ini
[Unit]
Description=KAIRO 7.1
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/kairo
EnvironmentFile=/opt/kairo/.env
ExecStart=/opt/kairo/.venv/bin/python -m uvicorn kairo.api.app:app \
          --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=3
# keep the agent's blast radius inside the service
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full
ReadWritePaths=/opt/kairo/data /opt/kairo/projects /opt/kairo/models \
                /opt/kairo/logs /opt/kairo/exports

[Install]
WantedBy=multi-user.target
```

Put TLS in front (Caddy is two lines):

```
kairo.example.com {
    reverse_proxy 127.0.0.1:8000 {
        flush_interval -1        # required: SSE must not be buffered
    }
}
```

`flush_interval -1` (or nginx `proxy_buffering off;`) is mandatory — otherwise step
events arrive in a burst when the turn ends and the live agent panel looks frozen.

## 3. Container

```bash
docker build -t kairo:7.1 .
docker run -d --name kairo -p 8000:8000 \
  -v kairo-data:/app/data -v kairo-projects:/app/projects \
  -v kairo-models:/app/models \
  -e KAIRO_API_KEY="$(openssl rand -hex 32)" kairo:7.1
```

Mount `models/` if you attach a GGUF. `data/`, `projects/`, `logs/` and `exports/` are the
only writable volumes KAIRO needs.

## 4. Attach a model

```bash
# Option A — local GGUF (recommended: Qwen3.5-2B Q4_K_M, Apache-2.0, ~1.40 GB)
pip install llama-cpp-python
cp Qwen3.5-2B-Instruct-Q4_K_M.gguf /opt/kairo/models/

# Option B — self-hosted endpoint (GPU box)
KAIRO_OPENAI_URL=http://gpu-host:8000/v1
KAIRO_OPENAI_MODEL=qwen2.5-7b-instruct
```

Restart KAIRO, open **System → Attach a stronger model** to confirm the registry sees it,
then run **Lab → Run evaluation** *before* advertising any capability.

## 5. First-run checklist

1. `data/bootstrap_key.txt` exists with mode 0600 → move the key to your secret store,
   delete the file, restart (a key from `KAIRO_API_KEY` will be used thereafter).
2. `KAIRO_REQUIRE_AUTH=1` (default) — never disable on a public host.
3. `GET /api/health` returns `status: ok`.
4. `make test` passes on the deployment host (proves the sandbox primitives work there).
5. `make eval` stores a baseline benchmark row.
6. Confirm the reverse proxy does not buffer SSE: send an agent turn and watch steps
   appear *during* execution, not after.
7. Confirm a destructive action prompts for approval (try deleting a scratch project).

## 6. Operations

| Task | Command |
|---|---|
| Backup | `cp data/kairo.db` + `tar projects/ models/` (all gitignored) |
| Logs | `logs/kairo.log`, `logs/audit.jsonl`, `logs/previews/*.log` |
| Train | `make train` or `POST /api/lab/train` |
| Evaluate | `make eval` |
| Rotate key | stop service, delete `data/bootstrap_key.txt`, `rm -f data/kairo.db` (or update the `users` row hash), restart |
| Reset a project | delete the workspace directory and the `projects` row |

## 7. Scaling limits (measured, not estimated)

* CPU decode is single-digit tok/s for 2B on 2 vCPU; concurrency is effectively 1 for
  chat quality. Use a GPU endpoint for multiple users.
* Preview servers: capped at 4 concurrent (`max_concurrent_servers`), LRU-evicted.
* Tool subprocesses: 1 GiB address space each by default.
* Training on this class of host: the 1.07M-param preset (minutes). Anything ≥1B is a
  GPU job — see docs/MODEL_SELECTION.md §5.
