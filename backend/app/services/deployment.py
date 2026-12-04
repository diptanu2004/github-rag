"""Settings that differ between local use and a public deployment, and the
per-request pieces that depend on them: the visitor's client id, their LLM key,
and rate limits.

RIE_PUBLIC=1 turns on public mode:
- every chat request must bring the visitor's own LLM key (BYOK); the server's
  keys in .env are never used for visitors;
- repos can be indexed only from public github.com URLs, within size caps, one
  at a time, and a few per hour per address;
- deleting repos is off (indexed repos are shared by all visitors).
Each of those can be set on its own with the variables below.

Read on every call rather than at import, so tests and a restarted worker see
the current environment.
"""
import os
import re
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from .llm_factory import LLMSettings, byok_providers


def _flag(name, default=False):
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _int(name, default):
    try:
        return int(os.getenv(name, ""))
    except ValueError:
        return default


class IndexingRejected(ValueError):
    """The repo is over one of the server's indexing caps; the message says which."""


def is_public():
    return _flag("RIE_PUBLIC")


def require_user_key():
    return _flag("REQUIRE_USER_KEY", default=is_public())


def allow_repo_delete():
    return _flag("ALLOW_REPO_DELETE", default=not is_public())


def allow_indexing():
    return _flag("ALLOW_INDEXING", default=True)


def github_only():
    return _flag("INDEX_GITHUB_ONLY", default=is_public())


def index_limits():
    """Caps on what one repo may cost to index. 0 means no cap."""
    public = is_public()
    return {
        "max_repo_mb": _int("INDEX_MAX_REPO_MB", 150 if public else 0),
        "max_files": _int("INDEX_MAX_FILES", 2500 if public else 0),
        "max_chunks": _int("INDEX_MAX_CHUNKS", 20000 if public else 0),
        "max_file_kb": _int("INDEX_MAX_FILE_KB", 512 if public else 0),
        "max_repos": _int("INDEX_MAX_REPOS", 40 if public else 0),
    }


def public_config():
    """What the frontend needs to know to set itself up. No secrets."""
    return {
        "public": is_public(),
        "require_user_key": require_user_key(),
        "allow_repo_delete": allow_repo_delete(),
        "allow_indexing": allow_indexing(),
        "index_github_only": github_only(),
        "index_limits": index_limits(),
        "providers": byok_providers(),
    }


# ---------------------------------------------------------------------------
# Who is asking

CLIENT_ID_RE = re.compile(r"[0-9a-fA-F-]{32,36}")
LOCAL_CLIENT = "local"


def client_id(request: Request):
    """The browser's anonymous id (a random UUID it keeps in localStorage).

    Chats and conversation memory are scoped to it, so visitors don't see each
    other's history. It is not authentication: anyone holding the id can read
    that browser's chats, the same as anyone holding the browser.
    """
    raw = (request.headers.get("x-client-id") or "").strip()
    if raw:
        if not CLIENT_ID_RE.fullmatch(raw):
            raise HTTPException(status_code=400, detail="Invalid X-Client-Id header.")
        return raw.lower()
    if is_public():
        raise HTTPException(status_code=400, detail="Missing X-Client-Id header.")
    return LOCAL_CLIENT


def llm_settings(request: Request):
    """LLMSettings from the BYOK headers, or None to use the server's config.

    X-LLM-Provider: gemini | groq
    X-LLM-Key:      the visitor's API key (used for this request only; never stored)
    X-LLM-Model:    optional; must be one of the provider's listed models
    """
    provider = (request.headers.get("x-llm-provider") or "").strip().lower()
    key = (request.headers.get("x-llm-key") or "").strip()

    if not provider and not key:
        if require_user_key():
            raise HTTPException(status_code=401, detail="Add your own API key in Settings to chat.")
        return None

    providers = byok_providers()
    if provider not in providers:
        raise HTTPException(status_code=400, detail=f"Provider must be one of: {', '.join(providers)}.")
    if not key:
        raise HTTPException(status_code=401, detail="The API key is empty. Add it in Settings.")
    if len(key) > 256 or not re.fullmatch(r"[\x21-\x7e]+", key):
        raise HTTPException(status_code=400, detail="That doesn't look like an API key.")

    models = providers[provider]["models"]
    model = (request.headers.get("x-llm-model") or "").strip() or models[0]
    if model not in models:
        raise HTTPException(status_code=400, detail=f"Model must be one of: {', '.join(models)}.")

    return LLMSettings(provider=provider, model=model, api_key=key, user_supplied=True)


# ---------------------------------------------------------------------------
# Rate limits (in memory, per process: enough for a single-worker deployment)

class RateLimiter:
    def __init__(self, limit, window_s):
        self.limit, self.window_s = limit, window_s
        self._hits = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key, now=None):
        """Record a hit for `key`; raise 429 if it is over the limit."""
        if self.limit <= 0:
            return
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                retry = int(self.window_s - (now - hits[0])) + 1
                raise HTTPException(status_code=429, detail=f"Too many requests. Try again in {retry} s.",
                                    headers={"Retry-After": str(retry)})
            hits.append(now)


def client_address(request: Request):
    """The caller's IP. Behind a proxy, run uvicorn with --proxy-headers (and
    --forwarded-allow-ips) so this is the visitor and not the proxy."""
    return request.client.host if request.client else "unknown"


_limiters = {}


def rate_limit(name, request: Request, limit, window_s):
    if not is_public() and not _flag("RATE_LIMIT_LOCAL"):
        return
    limiter = _limiters.get(name)
    if limiter is None or (limiter.limit, limiter.window_s) != (limit, window_s):
        limiter = _limiters[name] = RateLimiter(limit, window_s)
    limiter.check(client_address(request))
