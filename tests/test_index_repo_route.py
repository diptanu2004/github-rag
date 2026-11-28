"""/repos/add rejects unsafe subdirs before registering or cloning anything."""
import importlib
import json
import sys
import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    # The real pipeline loads the embedding model and opens the vector store at
    # import time; the route only needs run_indexing, so stub the module.
    calls = []
    stub = types.ModuleType("backend.app.pipelines.indexing_pipeline")
    stub.run_indexing = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "backend.app.pipelines.indexing_pipeline", stub)
    monkeypatch.delitem(sys.modules, "backend.app.routes.index_repo", raising=False)

    from backend.data.repos import repos_manager

    registry = tmp_path / "registry.json"
    monkeypatch.setattr(repos_manager, "REGISTRY_PATH", str(registry))

    # import_module, not `from ... import`: the package attribute would hand back
    # a copy bound to an earlier test's stub.
    index_repo = importlib.import_module("backend.app.routes.index_repo")

    app = FastAPI()
    app.include_router(index_repo.router, prefix="/repos")
    c = TestClient(app)
    c.calls, c.registry = calls, registry
    return c


@pytest.mark.parametrize("subdir", ["../../..", "/etc", "C:\\Windows", "src/../../x"])
def test_unsafe_subdir_returns_400_and_registers_nothing(client, subdir):
    r = client.post("/repos/add", json={"repo_url": "https://github.com/x/y", "subdir": subdir})

    assert r.status_code == 400
    assert client.calls == []
    assert not client.registry.exists()


def test_safe_subdir_is_normalized_before_indexing(client):
    r = client.post("/repos/add", json={"repo_url": "https://github.com/x/y", "subdir": "src\\pkg/"})

    assert r.status_code == 200
    assert client.calls[0]["subdirectory"] == "src/pkg"
    saved = json.loads(client.registry.read_text())["repos"][0]
    assert saved["subdir"] == "src/pkg"
    assert saved["repo_id"] == client.calls[0]["repo_id"]
