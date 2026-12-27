# KAIRO 7.1 — portable container image.
# CPU-only by design: the sandbox this project was developed in has no GPU, and KAIRO's
# intelligence is provider-agnostic (attach a GGUF or point at a GPU endpoint).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    KAIRO_ROOT=/app \
    KAIRO_HOST=0.0.0.0 \
    KAIRO_PORT=8000

WORKDIR /app

# curl is used by the readiness probes and the environment audit target.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY kairo ./kairo
COPY web ./web
COPY corpus ./corpus
COPY tests ./tests
COPY Makefile README.md ./
COPY docs ./docs

# Writable state — mount volumes to persist.
RUN mkdir -p data models projects exports logs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["python", "-m", "uvicorn", "kairo.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
