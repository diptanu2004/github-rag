"""rie_eval LLM layer: provider specs, config, and the OpenAI-compatible client
(run against a mock HTTP transport, so the real SDK code path is exercised)."""
import json

import httpx
import pytest

from rie_eval.llm import ChatClient, ConfigError, LLMError, ReplyCache, parse_spec, reset_clients, resolve
from rie_eval.llm.providers import normalize_tunnel_url

SECRET = "sk-test-not-a-real-key-123456"


@pytest.fixture(autouse=True)
def _fresh():
    reset_clients()
    yield
    reset_clients()


def chat_response(text, finish="stop"):
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}}


class Server:
    """Records requests; `reply(request, body)` returns (status, json)."""

    def __init__(self, reply):
        self.requests = []
        self.reply = reply

    def __call__(self, request):
        body = json.loads(request.content) if request.content else {}
        self.requests.append((request, body))
        status, payload = self.reply(request, body)
        return httpx.Response(status, json=payload)

    def client(self, spec, env, cache=None, **kw):
        return ChatClient(spec, cache=cache, env=env, http_client=httpx.Client(transport=httpx.MockTransport(self)), **kw)


# -- specs and config -------------------------------------------------------------------
def test_parse_spec():
    assert str(parse_spec("groq")) == "groq"
    assert parse_spec("Gemini:gemini-2.5-pro").model == "gemini-2.5-pro"
    assert parse_spec("kaggle:qwen2.5:7b").model == "qwen2.5:7b"  # only the first colon splits
    with pytest.raises(ConfigError, match="unknown LLM provider"):
        parse_spec("openai:gpt")


def test_resolve_defaults_and_missing_keys():
    r = resolve("groq", {"GROQ_API_KEY": SECRET})
    assert r.base_url == "https://api.groq.com/openai/v1" and r.model == "openai/gpt-oss-120b"
    assert resolve("groq", {"GROQ_API_KEY": SECRET, "GROQ_MODEL": "llama-3.3-70b-versatile"}).model == "llama-3.3-70b-versatile"
    assert resolve("gemini", {"GOOGLE_API_KEY": SECRET}).model == "gemini-2.5-flash"
    with pytest.raises(ConfigError, match="GROQ_API_KEY is not set"):
        resolve("groq", {})
    with pytest.raises(ConfigError, match="KAGGLE.md"):
        resolve("kaggle", {})


def test_kaggle_url_and_optional_key():
    r = resolve("kaggle", {"KAGGLE_BASE_URL": "https://abc-def.trycloudflare.com/"})
    assert r.base_url == "https://abc-def.trycloudflare.com/v1" and r.api_key is None and r.model is None
    assert normalize_tunnel_url("https://x.trycloudflare.com/v1") == "https://x.trycloudflare.com/v1"
    assert normalize_tunnel_url("http://localhost:8000") == "http://localhost:8000/v1"
    with pytest.raises(ConfigError, match="https"):
        normalize_tunnel_url("http://x.trycloudflare.com")
    with pytest.raises(ConfigError):
        normalize_tunnel_url("x.trycloudflare.com")


# -- the client ---------------------------------------------------------------------------
def test_request_shape_and_json_mode():
    srv = Server(lambda req, body: (200, chat_response('{"ok": true}')))
    c = srv.client("groq", {"GROQ_API_KEY": SECRET})
    reply = c.complete([{"role": "user", "content": "hi"}], json_mode=True, max_tokens=50)
    req, body = srv.requests[0]
    assert str(req.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {SECRET}"
    assert body["response_format"] == {"type": "json_object"}
    assert body["reasoning_effort"] == "low"   # gpt-oss spends max_tokens on reasoning
    assert body["model"] == "openai/gpt-oss-120b" and body["max_tokens"] == 50
    assert reply.text == '{"ok": true}' and reply.usage == {"prompt": 11, "completion": 3}
    assert c.label == "groq:openai/gpt-oss-120b"


def test_unsupported_json_mode_falls_back_once_and_is_remembered():
    def reply(req, body):
        if "response_format" in body:
            return 400, {"error": {"message": "response_format is not supported by this model"}}
        return 200, chat_response("{}")

    srv = Server(reply)
    c = srv.client("kaggle:m", {"KAGGLE_BASE_URL": "https://t.trycloudflare.com"})
    c.complete([{"role": "user", "content": "a"}], json_mode=True)
    c.complete([{"role": "user", "content": "b"}], json_mode=True)
    sent = [("response_format" in body) for _, body in srv.requests]
    assert sent == [True, False, False]
    assert str(srv.requests[0][0].url) == "https://t.trycloudflare.com/v1/chat/completions"
    assert srv.requests[0][0].headers["authorization"] == "Bearer EMPTY"


def test_kaggle_model_is_detected_from_the_server():
    def reply(req, body):
        if req.url.path.endswith("/models"):
            return 200, {"object": "list", "data": [{"id": "Qwen/Qwen2.5-7B-Instruct-AWQ", "object": "model",
                                                     "created": 0, "owned_by": "vllm"}]}
        return 200, chat_response("hi")

    srv = Server(reply)
    c = srv.client("kaggle", {"KAGGLE_BASE_URL": "https://t.trycloudflare.com", "KAGGLE_VLLM_KEY": SECRET})
    c.complete([{"role": "user", "content": "x"}])
    assert c.label == "kaggle:Qwen/Qwen2.5-7B-Instruct-AWQ"
    assert srv.requests[-1][1]["model"] == "Qwen/Qwen2.5-7B-Instruct-AWQ"


def test_kaggle_with_several_models_asks_for_one():
    srv = Server(lambda req, body: (200, {"object": "list", "data": [
        {"id": "a", "object": "model", "created": 0, "owned_by": "x"},
        {"id": "b", "object": "model", "created": 0, "owned_by": "x"}]}))
    c = srv.client("kaggle", {"KAGGLE_BASE_URL": "https://t.trycloudflare.com"})
    with pytest.raises(LLMError, match="KAGGLE_MODEL"):
        c.complete([{"role": "user", "content": "x"}])


def test_errors_are_fatal_or_per_item_and_never_echo_the_key():
    srv = Server(lambda req, body: (401, {"error": {"message": "invalid api key"}}))
    with pytest.raises(LLMError) as e:
        srv.client("groq", {"GROQ_API_KEY": SECRET}).complete([{"role": "user", "content": "x"}])
    assert e.value.fatal and "GROQ_API_KEY" in str(e.value) and SECRET not in str(e.value)

    srv = Server(lambda req, body: (400, {"error": {"message": "prompt is too long"}}))
    with pytest.raises(LLMError) as e:
        srv.client("gemini", {"GOOGLE_API_KEY": SECRET}).complete([{"role": "user", "content": "x"}])
    assert not e.value.fatal and "too long" in str(e.value)


def test_replies_are_cached(tmp_path):
    srv = Server(lambda req, body: (200, chat_response("cached text")))
    cache = ReplyCache(tmp_path / "c.sqlite")
    env = {"GOOGLE_API_KEY": SECRET}
    msgs = [{"role": "user", "content": "same"}]
    first = srv.client("gemini", env, cache=cache).complete(msgs)
    again = srv.client("gemini", env, cache=cache).complete(msgs)
    other = srv.client("gemini", env, cache=cache).complete(msgs, max_tokens=7)
    assert len(srv.requests) == 2 and not first.cached and again.cached and not other.cached
    assert again.text == "cached text"


def test_requests_are_paced_per_provider():
    now = [100.0]
    slept = []

    def sleep(s):
        slept.append(round(s, 2))
        now[0] += s

    srv = Server(lambda req, body: (200, chat_response("x")))
    c = srv.client("groq", {"GROQ_API_KEY": SECRET}, sleep=sleep, clock=lambda: now[0])
    c.complete([{"role": "user", "content": "1"}])
    c.complete([{"role": "user", "content": "2"}])
    assert slept == [round(60 / 25, 2)]


def test_groq_calls_are_paced_by_tokens_per_minute():
    now = [100.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    def reply(req, body):
        resp = chat_response("x")
        resp["usage"] = {"prompt_tokens": 3000, "completion_tokens": 500, "total_tokens": 3500}
        return 200, resp

    srv = Server(reply)
    c = srv.client("groq", {"GROQ_API_KEY": SECRET}, sleep=sleep, clock=lambda: now[0])
    c.complete([{"role": "user", "content": "a"}])
    c.complete([{"role": "user", "content": "b"}])   # 3.5k used: room for a small call
    slept.clear()
    c.complete([{"role": "user", "content": "c"}])   # 7k used in the last minute: must wait
    assert sum(slept) >= 50  # waited for the window to clear, not just the 2.4 s request gap
