"""Test bootstrap.

KAIRO_ROOT is redirected to a temporary directory *before* any kairo module is
imported, so tests never touch the real workspace, database, model checkpoints or
audit log. This is the isolation boundary for the whole suite.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="kairo-tests-"))
os.environ.setdefault("KAIRO_ROOT", str(_TMP))
os.environ.setdefault("KAIRO_REQUIRE_AUTH", "1")
os.environ.setdefault("KAIRO_RATE_LIMIT", "600")
os.environ.setdefault("KAIRO_API_KEY", "kairo_test_key_" + "x" * 24)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def tmp_root() -> Path:
    return _TMP


@pytest.fixture()
def workspace(tmp_path):
    from kairo.runtime.sandbox import Workspace
    return Workspace("test-project", root=tmp_path / "projects")


@pytest.fixture()
def executor(workspace):
    from kairo.runtime.sandbox import Executor
    return Executor(workspace)


@pytest.fixture()
def store(tmp_path):
    from kairo.memory.store import MemoryStore
    return MemoryStore(tmp_path / "test.db")


@pytest.fixture()
def api_client():
    from fastapi.testclient import TestClient
    from kairo.api.app import app
    from kairo.api.auth import bootstrap_owner
    bootstrap_owner()
    with TestClient(app) as client:
        yield client
