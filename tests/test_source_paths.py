"""Absolute local paths never leave the server: not in prompts, answers,
telemetry, the repo list or saved chats."""
import importlib
import os
import sys
import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.services import source_paths as sp
from backend.app.services.github_service import BASE_PATH, REPO_DIR

PROJECT = os.path.dirname(BASE_PATH)
INDEX = {
    "59a6f89d44": (os.path.join(REPO_DIR, "fastapi"), "fastapi"),
    "c5a5e8161e": (os.path.join(REPO_DIR, "c5a5e8161e"), "insightflow"),
}


def test_display_path_is_repo_relative():
    meta = {"source": os.path.join(REPO_DIR, "fastapi", "fastapi", "routing.py"), "repo_id": "59a6f89d44"}
    assert sp.display_path(meta, INDEX) == "fastapi/routing.py"
    meta = {"source": os.path.join(REPO_DIR, "c5a5e8161e", "src", "a.py"), "repo_id": "c5a5e8161e"}
    assert sp.display_path(meta, INDEX) == "src/a.py"


def test_display_path_never_returns_an_absolute_path():
    # deleted repo: falls back to the path inside its clone folder
    meta = {"source": os.path.join(REPO_DIR, "flask", "examples", "auth.py"), "repo_id": "0000000000"}
    assert sp.display_path(meta, INDEX) == "examples/auth.py"
    # outside every known root: the file name only
    assert sp.display_path({"source": r"D:\elsewhere\secret\x.py"}, INDEX) == "x.py"
    assert sp.display_path({"source": "/srv/app/data/y.py"}, INDEX) == "y.py"
    # already relative: unchanged, with forward slashes
    assert sp.display_path({"source": "pkg\\mod.py"}, INDEX) == "pkg/mod.py"
    assert sp.display_path({}, INDEX) == "unknown"


def test_display_repo_uses_the_name():
    assert sp.display_repo("59a6f89d44", INDEX) == "fastapi"
    assert sp.display_repo("ffffffffff", INDEX) == "unknown"
    assert sp.repo_name({"repo_url": "https://github.com/pallets/flask.git"}) == "flask"


def test_redact_rewrites_clone_project_and_home_paths():
    clone = os.path.join(REPO_DIR, "flask", "examples", "tutorial", "flaskr", "auth.py")
    text = f"(Source: `{clone}`, Lines 85-109)"
    assert sp.redact_local_paths(text) == "(Source: `examples/tutorial/flaskr/auth.py`, Lines 85-109)"

    # other casing and separators, as models and JSON write them
    odd = os.path.join(REPO_DIR, "fastapi", "fastapi", "routing.py").lower().replace(os.sep, "/")
    assert sp.redact_local_paths(f"see {odd}.") == "see fastapi/routing.py."
    doubled = os.path.join(REPO_DIR, "x", "a.py").replace("\\", "\\\\")
    assert sp.redact_local_paths(doubled) == "a.py"

    # chunk ids embed the source path
    chunk_id = os.path.join(REPO_DIR, "fastapi", "fastapi", "routing.py") + "_2586_2602"
    assert sp.redact_local_paths(chunk_id) == "fastapi/routing.py_2586_2602"

    assert sp.redact_local_paths(os.path.join(PROJECT, "rie_eval", "cli.py")) == "rie_eval/cli.py"
    home = os.path.expanduser("~")
    assert sp.redact_local_paths(os.path.join(home, "notes.txt")).startswith("~")
    assert home.lower() not in sp.redact_local_paths(f"x {home} y").lower()


def test_redact_leaves_ordinary_text_alone():
    text = 'Use `fastapi/routing.py` and @app.get("/users/me"); see https://x.dev/a/b.'
    assert sp.redact_local_paths(text) == text
    assert sp.redact_local_paths("") == "" and sp.redact_local_paths(None) is None


def test_generation_prompt_and_answer_have_no_local_paths(monkeypatch):
    import backend.app.graph.nodes.generation_node as gen

    clone = os.path.join(REPO_DIR, "fastapi")
    source = os.path.join(clone, "fastapi", "routing.py")
    monkeypatch.setattr(gen, "repo_index", lambda: {"59a6f89d44": (clone, "fastapi")})
    seen = {}

    class FakeLLM:
        def invoke(self, prompt):
            seen["prompt"] = prompt
            return types.SimpleNamespace(content=f"It is in {source}.")

    chunk = {"content": "def route(): pass", "distance": 0.1,
             "metadata": {"source": source, "repo_id": "59a6f89d44", "start_line": 1, "end_line": 1}}
    history = [{"role": "assistant", "content": f"Earlier I cited {source}"}]
    out = gen.generation_node({"query": "where?", "retrieved_chunks": [chunk],
                               "chat_history": history, "telemetry": {}}, llm=FakeLLM())

    assert "[Repo: fastapi] [File: fastapi/routing.py]" in seen["prompt"]
    assert clone.lower() not in seen["prompt"].lower()
    assert out["answer"] == "It is in fastapi/routing.py."
    assert out["chat_history"][-1]["content"] == out["answer"]


@pytest.fixture
def repos_client(tmp_path, monkeypatch):
    stub = types.ModuleType("backend.app.pipelines.indexing_pipeline")
    stub.run_indexing = lambda **kwargs: None
    monkeypatch.setitem(sys.modules, "backend.app.pipelines.indexing_pipeline", stub)
    monkeypatch.delitem(sys.modules, "backend.app.routes.index_repo", raising=False)
    from backend.data.repos import repos_manager

    monkeypatch.setattr(repos_manager, "REGISTRY_PATH", str(tmp_path / "registry.json"))
    repos_manager.save_registry({"repos": [{
        "repo_id": "59a6f89d44", "repo_url": "https://github.com/fastapi/fastapi", "subdir": "fastapi",
        "local_path": os.path.join(REPO_DIR, "fastapi"), "indexed": True, "embedding": [0.1, 0.2],
        "created_at": "2026-01-01",
    }]})
    index_repo = importlib.import_module("backend.app.routes.index_repo")
    app = FastAPI()
    app.include_router(index_repo.router, prefix="/repos")
    return TestClient(app)


def test_repo_list_hides_local_path_and_embedding(repos_client):
    repos = repos_client.get("/repos/").json()["repos"]
    assert repos == [{"repo_id": "59a6f89d44", "repo_url": "https://github.com/fastapi/fastapi",
                      "subdir": "fastapi", "indexed": True, "created_at": "2026-01-01"}]


def test_saved_chats_are_scrubbed_on_read(monkeypatch):
    from backend.app.routes import chat_history

    source = os.path.join(REPO_DIR, "flask", "src", "app.py")
    monkeypatch.setattr(chat_history, "adopt_unowned_chats", lambda client: None)
    monkeypatch.setattr(chat_history, "get_all_chats", lambda client: [
        {"id": "c1", "title": "", "repo_ids": [], "messages": [{"role": "assistant", "content": f"See {source}"}]}])
    monkeypatch.setattr(chat_history, "get_chat", lambda client, cid: {
        "title": "", "repo_ids": [], "messages": [{"role": "assistant", "content": source}]})
    app = FastAPI()
    app.include_router(chat_history.router, prefix="/chats")
    client = TestClient(app)

    assert client.get("/chats/").json()[0]["messages"][0]["content"] == "See src/app.py"
    assert client.get("/chats/c1").json()["messages"][0]["content"] == "src/app.py"
