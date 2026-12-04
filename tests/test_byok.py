"""Bring-your-own-key and public-deployment behaviour."""
import importlib
import sqlite3
import sys
import types

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from backend.app.services import deployment, llm_factory
from backend.app.services.llm_factory import LLMSettings

CLIENT_A = "11111111-1111-4111-8111-111111111111"
CLIENT_B = "22222222-2222-4222-8222-222222222222"
GROQ_KEY = "gsk_" + "x" * 40


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("RIE_PUBLIC", "REQUIRE_USER_KEY", "ALLOW_REPO_DELETE", "ALLOW_INDEXING", "INDEX_GITHUB_ONLY",
                 "BYOK_GEMINI_MODELS", "BYOK_GROQ_MODELS", "RATE_LIMIT_LOCAL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(deployment, "_limiters", {})


def make_request(headers):
    raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    return Request({"type": "http", "headers": raw, "client": ("1.2.3.4", 1)})


# --- headers -> settings ----------------------------------------------------

def test_no_byok_headers_uses_server_config_locally():
    assert deployment.llm_settings(make_request({})) is None


def test_public_mode_requires_a_visitor_key(monkeypatch):
    monkeypatch.setenv("RIE_PUBLIC", "1")
    with pytest.raises(HTTPException) as e:
        deployment.llm_settings(make_request({}))
    assert e.value.status_code == 401


def test_byok_headers_become_settings_with_default_model():
    s = deployment.llm_settings(make_request({"X-LLM-Provider": "Groq", "X-LLM-Key": GROQ_KEY}))
    assert (s.provider, s.model, s.api_key, s.user_supplied) == ("groq", "openai/gpt-oss-120b", GROQ_KEY, True)
    assert GROQ_KEY not in repr(s)


@pytest.mark.parametrize("headers, status", [
    ({"X-LLM-Provider": "colab", "X-LLM-Key": GROQ_KEY}, 400),        # server-only provider
    ({"X-LLM-Provider": "openai", "X-LLM-Key": GROQ_KEY}, 400),
    ({"X-LLM-Provider": "groq"}, 401),                                # no key
    ({"X-LLM-Provider": "groq", "X-LLM-Key": "a b"}, 400),            # not a key
    ({"X-LLM-Provider": "groq", "X-LLM-Key": "k" * 300}, 400),
    ({"X-LLM-Provider": "groq", "X-LLM-Key": GROQ_KEY, "X-LLM-Model": "gpt-9"}, 400),
])
def test_bad_byok_headers_are_rejected(headers, status):
    with pytest.raises(HTTPException) as e:
        deployment.llm_settings(make_request(headers))
    assert e.value.status_code == status
    assert GROQ_KEY not in str(e.value.detail)


def test_model_lists_can_be_overridden(monkeypatch):
    monkeypatch.setenv("BYOK_GEMINI_MODELS", "gemini-9-flash, gemini-9-pro")
    s = deployment.llm_settings(make_request({"X-LLM-Provider": "gemini", "X-LLM-Key": "AIza" + "y" * 35,
                                              "X-LLM-Model": "gemini-9-pro"}))
    assert s.model == "gemini-9-pro"
    assert deployment.public_config()["providers"]["gemini"]["models"][0] == "gemini-9-flash"


def test_client_id_header(monkeypatch):
    assert deployment.client_id(make_request({"X-Client-Id": CLIENT_A.upper()})) == CLIENT_A
    assert deployment.client_id(make_request({})) == deployment.LOCAL_CLIENT
    with pytest.raises(HTTPException):
        deployment.client_id(make_request({"X-Client-Id": "../../etc"}))
    monkeypatch.setenv("RIE_PUBLIC", "1")
    with pytest.raises(HTTPException):
        deployment.client_id(make_request({}))


# --- per-request model --------------------------------------------------------

def test_get_llm_uses_the_request_key_only_inside_the_block(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "server-key-123456")
    visitor = LLMSettings("groq", "llama-3.3-70b-versatile", GROQ_KEY, True)

    with llm_factory.use_llm_settings(visitor):
        llm = llm_factory.get_llm()
        assert type(llm).__name__ == "ChatGroq"
        assert llm.groq_api_key.get_secret_value() == GROQ_KEY
        assert llm_factory.structured_output_kwargs() == {}  # llama: tool calling, not json_schema
    assert llm_factory.current_settings().provider == "gemini"
    assert llm_factory.current_settings().api_key == "server-key-123456"


def test_gpt_oss_gets_json_schema():
    s = LLMSettings("groq", "openai/gpt-oss-20b", GROQ_KEY)
    assert llm_factory.structured_output_kwargs(s) == {"method": "json_schema"}


@pytest.mark.parametrize("error, status", [
    (RuntimeError("Error code: 401 - {'error': {'message': 'Invalid API Key'}}"), 401),
    (RuntimeError("400 API key not valid. Please pass a valid API key. [reason: API_KEY_INVALID]"), 401),
    (RuntimeError("Error code: 429 - Rate limit reached for model"), 429),
    (RuntimeError("429 RESOURCE_EXHAUSTED quota"), 429),
    (RuntimeError("The model `x` has been decommissioned"), 400),
    (TimeoutError("read timed out"), 502),
])
def test_provider_errors_map_to_visitor_messages(error, status):
    got, message = llm_factory.classify_llm_error(error, LLMSettings("groq", "m", GROQ_KEY))
    assert got == status and GROQ_KEY not in message


def test_missing_key_is_a_401():
    assert llm_factory.classify_llm_error(RuntimeError("x"), LLMSettings("gemini", "m", None))[0] == 401


def test_scrub_key():
    s = LLMSettings("groq", "m", GROQ_KEY)
    assert llm_factory.scrub_key(f"bad key {GROQ_KEY}!", s) == "bad key ***!"


# --- rate limiter ---------------------------------------------------------------

def test_rate_limiter_window():
    limiter = deployment.RateLimiter(2, 60)
    limiter.check("ip", now=0)
    limiter.check("ip", now=1)
    with pytest.raises(HTTPException) as e:
        limiter.check("ip", now=2)
    assert e.value.status_code == 429 and e.value.headers["Retry-After"] == "59"
    limiter.check("other", now=2)
    limiter.check("ip", now=61)


# --- chats scoped per browser ------------------------------------------------------

@pytest.fixture
def chat_db(monkeypatch):
    from backend.app.services import chat_db as db

    monkeypatch.setattr(db, "conn", sqlite3.connect(":memory:", check_same_thread=False))
    db.init_db()
    return db


@pytest.fixture
def chats_client(chat_db, monkeypatch):
    from backend.app.routes import chat_history

    deleted = []
    monkeypatch.setattr(chat_history, "delete_thread", lambda c, chat: deleted.append((c, chat)))
    app = FastAPI()
    app.include_router(chat_history.router, prefix="/chats")
    client = TestClient(app)
    client.deleted = deleted
    return client


def save(client, who, chat_id, text="hi"):
    return client.post("/chats/", headers={"X-Client-Id": who},
                       json={"chat_id": chat_id, "messages": [{"role": "user", "content": text}],
                             "repo_ids": [], "title": text})


def test_chats_are_scoped_to_the_browser(chats_client):
    assert save(chats_client, CLIENT_A, "chat-a").status_code == 200
    assert save(chats_client, CLIENT_B, "chat-b").status_code == 200

    mine = chats_client.get("/chats/", headers={"X-Client-Id": CLIENT_A}).json()
    assert [c["id"] for c in mine] == ["chat-a"]
    assert chats_client.get("/chats/chat-a", headers={"X-Client-Id": CLIENT_B}).json()["messages"] == []


def test_a_browser_cannot_overwrite_or_delete_another_browsers_chat(chats_client):
    save(chats_client, CLIENT_A, "chat-a", "original")
    assert save(chats_client, CLIENT_B, "chat-a", "hijack").status_code == 403

    chats_client.delete("/chats/chat-a", headers={"X-Client-Id": CLIENT_B})
    assert chats_client.deleted == []
    mine = chats_client.get("/chats/", headers={"X-Client-Id": CLIENT_A}).json()
    assert mine[0]["messages"][0]["content"] == "original"

    chats_client.delete("/chats/chat-a", headers={"X-Client-Id": CLIENT_A})
    assert chats_client.deleted == [(CLIENT_A, "chat-a")]
    assert chats_client.get("/chats/", headers={"X-Client-Id": CLIENT_A}).json() == []


def test_old_unowned_chats_are_adopted_locally_but_never_in_public(chats_client, chat_db, monkeypatch):
    chat_db.conn.execute("INSERT INTO chats (id, messages, repo_ids, title) VALUES ('old', '[]', '[]', 't')")
    monkeypatch.setenv("RIE_PUBLIC", "1")
    assert chats_client.get("/chats/", headers={"X-Client-Id": CLIENT_B}).json() == []
    monkeypatch.delenv("RIE_PUBLIC")
    assert [c["id"] for c in chats_client.get("/chats/", headers={"X-Client-Id": CLIENT_A}).json()] == ["old"]


# --- chat route -----------------------------------------------------------------------

@pytest.fixture
def chat_client(chat_db, monkeypatch, tmp_path):
    """The chat route with a fake graph that records what each turn ran with."""
    seen = []

    class FakeGraph:
        def get_state(self, config):
            return types.SimpleNamespace(values={})

        def invoke(self, state, config):
            settings = llm_factory.current_settings()
            seen.append({"state": state, "thread": config["configurable"]["thread_id"], "settings": settings})
            if state["query"] == "boom":
                raise llm_factory.LLMCallError(RuntimeError("Error code: 401 - Invalid API Key " + settings.api_key))
            return {"answer": "ok", "selected_repos": state["selected_repos"], "telemetry": {}}

    builder = types.ModuleType("backend.app.graph.graph_builder")
    builder.build_graph = FakeGraph
    monkeypatch.setitem(sys.modules, "backend.app.graph.graph_builder", builder)
    monkeypatch.delitem(sys.modules, "backend.app.routes.chat", raising=False)
    chat = importlib.import_module("backend.app.routes.chat")
    monkeypatch.setattr(chat, "get_indexed_repo_ids", lambda: ["aaaaaaaaaa", "bbbbbbbbbb"])

    app = FastAPI()
    app.include_router(chat.router, prefix="/chat")
    client = TestClient(app)
    client.seen = seen
    return client


BYOK = {"X-Client-Id": CLIENT_A, "X-LLM-Provider": "groq", "X-LLM-Key": GROQ_KEY}


def test_chat_runs_with_the_visitors_key_and_a_client_scoped_thread(chat_client, monkeypatch):
    monkeypatch.setenv("RIE_PUBLIC", "1")
    r = chat_client.post("/chat/", headers=BYOK, json={"query": "q", "chat_id": "c1", "repo_ids": ["aaaaaaaaaa"]})
    assert r.status_code == 200
    run = chat_client.seen[0]
    assert run["settings"].api_key == GROQ_KEY and run["thread"] == f"{CLIENT_A}:c1"
    assert GROQ_KEY not in str(run["state"])  # never in graph state, so never checkpointed
    assert llm_factory.current_settings().api_key != GROQ_KEY  # gone after the request


def test_public_chat_without_a_key_is_refused_before_any_work(chat_client, monkeypatch):
    monkeypatch.setenv("RIE_PUBLIC", "1")
    r = chat_client.post("/chat/", headers={"X-Client-Id": CLIENT_A}, json={"query": "q", "chat_id": "c1"})
    assert r.status_code == 401 and chat_client.seen == []


def test_rejected_key_becomes_a_401_without_echoing_it(chat_client):
    r = chat_client.post("/chat/", headers=BYOK, json={"query": "boom", "chat_id": "c1"})
    assert r.status_code == 401
    assert "rejected the API key" in r.json()["error"] and GROQ_KEY not in r.text


def test_deleted_repos_are_dropped_from_the_query(chat_client):
    r = chat_client.post("/chat/", headers=BYOK, json={"query": "q", "chat_id": "c1",
                                                        "repo_ids": ["aaaaaaaaaa", "dddddddddd"]})
    assert r.json()["selected_repos"] == ["aaaaaaaaaa"]
    r = chat_client.post("/chat/", headers=BYOK, json={"query": "q", "chat_id": "c2", "repo_ids": ["dddddddddd"]})
    assert r.status_code == 400


def test_chat_on_another_browsers_chat_id_is_refused(chat_client, chat_db):
    chat_db.save_chat(CLIENT_B, "theirs", [], [], "t")
    r = chat_client.post("/chat/", headers=BYOK, json={"query": "q", "chat_id": "theirs"})
    assert r.status_code == 403


def test_public_chat_is_rate_limited(chat_client, monkeypatch):
    monkeypatch.setenv("RIE_PUBLIC", "1")
    monkeypatch.setenv("CHAT_RATE_PER_MIN", "2")
    codes = [chat_client.post("/chat/", headers=BYOK, json={"query": "q", "chat_id": "c1"}).status_code
             for _ in range(3)]
    assert codes == [200, 200, 429]


# --- repos in public mode -----------------------------------------------------------

@pytest.fixture
def repos_client(tmp_path, monkeypatch):
    calls = []
    stub = types.ModuleType("backend.app.pipelines.indexing_pipeline")
    stub.run_indexing = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "backend.app.pipelines.indexing_pipeline", stub)
    monkeypatch.delitem(sys.modules, "backend.app.routes.index_repo", raising=False)
    from backend.data.repos import repos_manager

    monkeypatch.setattr(repos_manager, "REGISTRY_PATH", str(tmp_path / "registry.json"))
    index_repo = importlib.import_module("backend.app.routes.index_repo")
    monkeypatch.setattr(index_repo, "_github_size_mb", lambda url: 5.0)
    from backend.app.routes import delete_repo

    app = FastAPI()
    app.include_router(index_repo.router, prefix="/repos")
    app.include_router(delete_repo.router, prefix="/delete")
    client = TestClient(app)
    client.calls, client.module = calls, index_repo
    return client


@pytest.mark.parametrize("url", ["file:///etc", "https://gitlab.com/a/b", "https://github.com/a",
                                 "https://github.com/a/b/tree/main", "--upload-pack=x", "ext::sh -c id",
                                 "https://github.com/a/..", "http://github.com/a/b"])
def test_public_indexing_takes_only_github_repo_urls(repos_client, monkeypatch, url):
    monkeypatch.setenv("RIE_PUBLIC", "1")
    r = repos_client.post("/repos/add", json={"repo_url": url})
    assert r.status_code == 400 and repos_client.calls == []


def test_public_indexing_canonicalises_and_passes_limits(repos_client, monkeypatch):
    monkeypatch.setenv("RIE_PUBLIC", "1")
    r = repos_client.post("/repos/add", json={"repo_url": "https://github.com/Pallets/flask.git/"})
    assert r.status_code == 200
    call = repos_client.calls[0]
    assert call["repo_url"] == "https://github.com/Pallets/flask"
    assert call["limits"]["max_files"] > 0


def test_public_indexing_refuses_big_repos_before_cloning(repos_client, monkeypatch):
    monkeypatch.setenv("RIE_PUBLIC", "1")
    monkeypatch.setattr(repos_client.module, "_github_size_mb", lambda url: 900.0)
    r = repos_client.post("/repos/add", json={"repo_url": "https://github.com/big/repo"})
    assert r.status_code == 413 and repos_client.calls == []


def test_over_the_cap_index_is_cleaned_up(repos_client, monkeypatch):
    monkeypatch.setenv("RIE_PUBLIC", "1")
    from backend.data.repos import repos_manager

    def reject(**kwargs):
        raise deployment.IndexingRejected("too many files")

    monkeypatch.setattr(repos_client.module, "run_indexing", reject)
    cleaned = []
    monkeypatch.setattr(repos_client.module, "_clean_up_failed", cleaned.append)
    r = repos_client.post("/repos/add", json={"repo_url": "https://github.com/a/b"})
    assert r.status_code == 413 and r.json()["detail"] == "too many files"
    assert len(cleaned) == 1


def test_public_mode_disables_repo_delete(repos_client, monkeypatch):
    monkeypatch.setenv("RIE_PUBLIC", "1")
    assert repos_client.delete("/delete/aaaaaaaaaa").status_code == 403


def test_config_endpoint_exposes_no_secrets(monkeypatch):
    monkeypatch.setenv("RIE_PUBLIC", "1")
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    from backend.app.routes import settings

    app = FastAPI()
    app.include_router(settings.router)
    r = TestClient(app).get("/config")
    body = r.json()
    assert body["public"] and body["require_user_key"] and not body["allow_repo_delete"]
    assert set(body["providers"]) == {"gemini", "groq"}
    assert GROQ_KEY not in r.text
