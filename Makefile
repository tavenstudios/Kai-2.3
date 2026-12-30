# KAIRO 7.1 — development & operations entry points.
# Created by TAVEN STUDIOS. Every target below runs a real command.
PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: help setup runtime run test train eval audit corpus key checkpoint clean distclean

help:
	@echo "KAIRO 7.1 — make targets"
	@echo "  setup      create .venv and install dependencies"
	@echo "  run        serve the product on 0.0.0.0:8000"
	@echo "  runtime    build the GGUF inference runtime (llama.cpp, ~40 min on 2 vCPU)"
	@echo "  test       run the full test suite"
	@echo "  corpus     build the deterministic training corpus"
	@echo "  train      train the in-repo nano model (real optimisation run)"
	@echo "  eval       run the evaluation suite and store a benchmark row"
	@echo "  audit      print the environment capability report"
	@echo "  key        print the owner API key for the sign-in screen"
	@echo "  checkpoint show the current model checkpoint metadata"
	@echo "  clean      remove caches (keeps data/, models/, projects/)"
	@echo "  distclean  remove caches AND generated data/models/projects"

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

# GGUF inference needs llama.cpp bindings. There is no prebuilt wheel for this
# platform, so KAIRO builds them from source with the pip-installable toolchain.
runtime:
	$(PIP) install cmake ninja
	$(PIP) install llama-cpp-python
	@$(PY) -c "import llama_cpp, kairo.core.gguf as g; print('runtime ok:', g.llama_cpp_available())"

run:
	$(PY) -m uvicorn kairo.api.app:app --host 0.0.0.0 --port $${KAIRO_PORT:-8000}

test:
	$(PY) -m pytest tests -q

corpus:
	$(PY) -m kairo.lab.corpus

train:
	ulimit -v 1600000 2>/dev/null || true; \
	$(PY) -m kairo.lab.train --preset nano-1 --steps $${STEPS:-900} --batch $${BATCH:-6}

eval:
	$(PY) -m kairo.lab.eval --suite $${SUITE:-core}

key:
	@if [ -f data/bootstrap_key.txt ]; then \
	  echo "Owner API key (paste into the sign-in screen):"; \
	  sed -n 's/^key: //p' data/bootstrap_key.txt; \
	else echo "No key yet — start KAIRO once (make run) and it will create one."; fi

checkpoint:
	@$(PY) -c "import json,pathlib; p=pathlib.Path('models/nano-1/model.npz.json'); \
	print(json.dumps(json.loads(p.read_text()), indent=2) if p.exists() else 'no checkpoint yet — run make train')"

audit:
	@echo "CPU:  $$(nproc) vCPU  |  $$(lscpu | sed -n 's/Model name: *//p' | head -1)"
	@echo "RAM:  $$(free -h | awk '/^Mem:/{print $$2" total, "$$7" available"}')"
	@echo "DISK: $$(df -h / | awk 'NR==2{print $$4" free of "$$2}')"
	@echo "GPU:  $$(command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name --format=csv,noheader || echo none)"
	@echo "PY:   $$($(PY) -V)"
	@for u in https://pypi.org https://github.com https://huggingface.co; do \
	  printf '%-28s %s\n' "$$u" "$$(curl -s -o /dev/null -m 8 -w '%{http_code}' $$u)"; done

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
	find projects -name '.kairo_exec_*.py' -delete 2>/dev/null || true

distclean: clean
	rm -rf data models projects exports logs corpus/kairo_corpus_v1.txt
