"""One chat client for groq, gemini and kaggle (all OpenAI-compatible).

- Pacing: calls to one provider are spaced to stay under its free-tier RPM;
  429s are retried by the SDK, honouring Retry-After.
- Cache: replies are stored by (llm, messages, options), so reruns are free.
- JSON mode is requested where the server supports it; a server that rejects
  `response_format` or `reasoning_effort` gets the plain request instead, once,
  and the client remembers.
- Errors: LLMError(fatal=True) means stop the run (bad key, quota gone, tunnel
  down); fatal=False means this one request failed (e.g. prompt too long).
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

from .cache import ReplyCache, cache_key
from .providers import parse_spec, resolve

MAX_SDK_RETRIES = 5
_last_call = {}  # provider name -> monotonic time of its last request (shared by clients of one provider)
_token_log = {}  # model label -> deque[(monotonic time, tokens)] of the last minute
TPM_HEADROOM = 0.85
EST_OUTPUT_TOKENS = 800  # completion estimate before the reply is known (reasoning included)


class LLMError(RuntimeError):
    def __init__(self, message, fatal=True):
        super().__init__(message)
        self.fatal = fatal


@dataclass
class Reply:
    text: str
    finish: str | None = None
    usage: dict = field(default_factory=dict)
    cached: bool = False
    seconds: float = 0.0


class ChatClient:
    def __init__(self, spec, cache: ReplyCache | None = None, env=None, http_client=None,
                 sleep=time.sleep, clock=time.monotonic):
        from openai import OpenAI

        self.spec = parse_spec(spec)
        self.cfg = resolve(self.spec, env)
        self.provider = self.cfg.provider
        self.cache = cache
        self._sleep, self._clock = sleep, clock
        self._model = self.cfg.model
        self._json_mode_ok = True
        self._extras_ok = True
        self.stats = Counter()
        self.client = OpenAI(base_url=self.cfg.base_url, api_key=self.cfg.api_key or "EMPTY",
                             timeout=self.provider.timeout, max_retries=MAX_SDK_RETRIES, http_client=http_client)

    # -- identity -------------------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            self._model = self._detect_model()
        return self._model

    @property
    def label(self):
        return f"{self.provider.name}:{self.model}"

    def _detect_model(self):
        try:
            ids = sorted(m.id for m in self.client.models.list())
        except Exception as e:  # noqa: BLE001 - any failure here means the server isn't usable
            raise LLMError(f"{self.provider.name}: could not list models at the tunnel "
                           f"({type(e).__name__}); is the Kaggle server running?") from None
        if len(ids) != 1:
            raise LLMError(f"{self.provider.name}: set {self.provider.model_env} or use "
                           f"{self.provider.name}:<model>; the server lists {ids or 'no models'}")
        return ids[0]

    def _extras(self):
        """Reasoning models spend max_tokens on thinking first; keep it short."""
        m = self.model.lower()
        if (self.provider.name == "groq" and "gpt-oss" in m) or (self.provider.name == "gemini" and "2.5" in m):
            return {"reasoning_effort": "low"}
        return {}

    # -- calls ----------------------------------------------------------------
    def _pace(self):
        if not self.provider.rpm:
            return
        gap = 60.0 / self.provider.rpm
        last = _last_call.get(self.provider.name)
        now = self._clock()
        if last is not None and now - last < gap:
            self._sleep(gap - (now - last))
        _last_call[self.provider.name] = self._clock()

    def _pace_tokens(self, estimate):
        """Wait until this model's last-minute token use leaves room for `estimate`
        (Groq's free tier allows 8k tokens/minute per model; 429 retries alone can
        stall a long run)."""
        if not self.provider.tpm:
            return
        from collections import deque

        window = _token_log.setdefault(self.label, deque())
        budget = self.provider.tpm * TPM_HEADROOM
        while True:
            now = self._clock()
            while window and now - window[0][0] >= 60:
                window.popleft()
            used = sum(t for _, t in window)
            if not window or used + estimate <= budget:
                return
            self._sleep(max(0.5, 60 - (now - window[0][0]) + 0.5))

    def _record_tokens(self, tokens):
        if self.provider.tpm:
            from collections import deque

            _token_log.setdefault(self.label, deque()).append((self._clock(), tokens))

    def complete(self, messages, json_mode=False, max_tokens=1024, temperature=0.0) -> Reply:
        payload = {"messages": messages, "json": json_mode, "max_tokens": max_tokens, "temperature": temperature}
        key = cache_key(self.label, payload)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.stats["cached"] += 1
                return Reply(hit["text"], hit["finish"], hit["usage"], cached=True)

        estimate = sum(len(m.get("content") or "") for m in messages) // 4 + min(max_tokens, EST_OUTPUT_TOKENS)
        self._pace_tokens(estimate)
        started = self._clock()
        resp = self._create(messages, json_mode, max_tokens, temperature)
        choice = resp.choices[0]
        text = choice.message.content or ""
        usage = {}
        if resp.usage is not None:
            usage = {"prompt": resp.usage.prompt_tokens or 0, "completion": resp.usage.completion_tokens or 0}
        self._record_tokens(usage.get("prompt", 0) + usage.get("completion", 0) or estimate)
        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += usage.get("prompt", 0)
        self.stats["completion_tokens"] += usage.get("completion", 0)
        if self.cache is not None and text.strip():
            self.cache.put(key, self.label, text, choice.finish_reason, usage)
        return Reply(text, choice.finish_reason, usage, seconds=self._clock() - started)

    def _create(self, messages, json_mode, max_tokens, temperature):
        import openai

        name = self.provider.name
        for attempt in range(3):
            kwargs = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
            optional = {}
            if json_mode and self._json_mode_ok:
                optional["response_format"] = {"type": "json_object"}
            if self._extras_ok:
                optional.update(self._extras())
            self._pace()
            try:
                if self.provider.name == "kaggle":
                    # Stream so the Cloudflare tunnel sees bytes early: it cuts a request
                    # off after ~100 s without a response, and a 32B model on T4s can
                    # take that long to finish a long answer.
                    stream = self.client.chat.completions.create(
                        **kwargs, **optional, stream=True, stream_options={"include_usage": True})
                    return _collect(stream)
                return self.client.chat.completions.create(**kwargs, **optional)
            except openai.BadRequestError as e:
                msg = str(getattr(e, "message", e))
                # A server that doesn't know an optional parameter: drop it and retry.
                if "response_format" in optional and ("response_format" in msg or "json" in msg.lower()):
                    self._json_mode_ok = False
                    continue
                if "reasoning_effort" in optional and "reasoning" in msg.lower():
                    self._extras_ok = False
                    continue
                raise LLMError(f"{name}: request rejected: {msg[:300]}", fatal=False) from None
            except openai.AuthenticationError:
                raise LLMError(f"{name}: authentication failed; check {self.provider.key_env}") from None
            except openai.PermissionDeniedError:
                raise LLMError(f"{name}: permission denied for model {self.model}") from None
            except openai.NotFoundError:
                raise LLMError(f"{name}: model {self.model!r} not found") from None
            except openai.RateLimitError as e:
                detail = " ".join(str(getattr(e, "message", "")).split())[:240]
                raise LLMError(f"{name}: rate limit or quota still exhausted after retries ({detail}); "
                               f"rerun later (finished calls are cached)") from None
            except (openai.APITimeoutError, openai.APIConnectionError) as e:
                hint = "; check the Cloudflare tunnel and that replies finish within ~100 s" if name == "kaggle" else ""
                raise LLMError(f"{name}: no response ({type(e).__name__}){hint}") from None
            except openai.InternalServerError as e:
                raise LLMError(f"{name}: server error {getattr(e, 'status_code', '')} after retries") from None
            except openai.APIError as e:  # e.g. an error event inside a stream: the server broke mid-reply
                detail = " ".join(str(getattr(e, "message", e)).split())[:240]
                raise LLMError(f"{name}: the server failed while answering ({detail})") from None
        raise LLMError(f"{name}: request rejected even without optional parameters", fatal=False)


def _collect(stream):
    """A streamed completion, gathered into the shape of a non-streamed one."""
    from types import SimpleNamespace

    parts, finish, usage = [], None, None
    for chunk in stream:
        if getattr(chunk, "usage", None) is not None:
            usage = chunk.usage
        for choice in chunk.choices or ():
            if choice.delta is not None and choice.delta.content:
                parts.append(choice.delta.content)
            if choice.finish_reason:
                finish = choice.finish_reason
    message = SimpleNamespace(content="".join(parts))
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=usage)


_clients = {}


def get_client(spec, cache=None, env=None) -> ChatClient:
    """One client per spec, so roles sharing a model share pacing and stats."""
    spec = parse_spec(spec)
    key = str(spec)
    if key not in _clients:
        _clients[key] = ChatClient(spec, cache=cache, env=env)
    return _clients[key]


def reset_clients():
    _clients.clear()
    _last_call.clear()
    _token_log.clear()
