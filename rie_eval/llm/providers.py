"""The three LLM providers every LLM stage of the harness can use.

All three speak the OpenAI chat-completions API, so one client covers them:

  groq     https://api.groq.com/openai/v1                        GROQ_API_KEY
           model: spec, else GROQ_MODEL, else openai/gpt-oss-120b
  gemini   https://generativelanguage.googleapis.com/v1beta/openai/   GOOGLE_API_KEY
           model: spec, else gemini-2.5-flash
  kaggle   KAGGLE_BASE_URL (the Cloudflare tunnel in front of a vLLM server
           on a Kaggle GPU; see KAGGLE.md), else the endpoint `rie_eval kaggle
           up` saved (RIE_KAGGLE_ENDPOINT_FILE); KAGGLE_VLLM_KEY (the vLLM API
           key; named apart from the Kaggle CLI's own KAGGLE_KEY)
           model: spec, else KAGGLE_MODEL, else the saved endpoint's model,
           else the one model the server lists

A spec is "provider" or "provider:model", e.g. "groq:llama-3.3-70b-versatile"
or "kaggle:Qwen/Qwen2.5-7B-Instruct-AWQ". Only the first colon splits, so
model names with colons work. Error messages name env vars, never their values.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str | None        # fixed URL, or None to read base_url_env
    base_url_env: str | None
    key_env: str
    key_required: bool
    default_model: str | None
    model_env: str | None
    rpm: float | None           # requests per minute we allow ourselves (free tiers); None = no pacing
    timeout: float              # seconds per request
    tpm: int | None = None      # tokens per minute per model (the binding free-tier limit on Groq)


PROVIDERS = {
    "groq": Provider("groq", "https://api.groq.com/openai/v1", None, "GROQ_API_KEY", True,
                     "openai/gpt-oss-120b", "GROQ_MODEL", 25, 90, tpm=8000),
    "gemini": Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", None,
                       "GOOGLE_API_KEY", True, "gemini-2.5-flash", None, 8, 120),
    # Cloudflare quick tunnels return 524 after ~100 s, so give up just before.
    "kaggle": Provider("kaggle", None, "KAGGLE_BASE_URL", "KAGGLE_VLLM_KEY", False,
                       None, "KAGGLE_MODEL", None, 95),
}


@dataclass(frozen=True)
class LLMSpec:
    provider: str
    model: str | None = None

    def __str__(self):
        return f"{self.provider}:{self.model}" if self.model else self.provider


@dataclass(frozen=True)
class Resolved:
    provider: Provider
    base_url: str
    api_key: str | None
    model: str | None           # None: ask the server (kaggle)


def parse_spec(text) -> LLMSpec:
    if isinstance(text, LLMSpec):
        return text
    provider, _, model = str(text).strip().partition(":")
    provider = provider.strip().lower()
    if provider not in PROVIDERS:
        raise ConfigError(f"unknown LLM provider {provider!r}; expected one of {', '.join(PROVIDERS)}")
    return LLMSpec(provider, model.strip() or None)


def normalize_tunnel_url(url):
    """https://x.trycloudflare.com[/][v1] -> https://x.trycloudflare.com/v1.
    Plain http only for a server on this machine."""
    url = url.strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ConfigError("KAGGLE_BASE_URL must be an http(s) URL, e.g. https://<name>.trycloudflare.com/v1")
    if parsed.scheme == "http" and parsed.hostname not in ("localhost", "127.0.0.1"):
        raise ConfigError("KAGGLE_BASE_URL must use https (the Cloudflare tunnel URL); http is for localhost only")
    return url if url.endswith("/v1") else url + "/v1"


def resolve(spec, env=None) -> Resolved:
    spec = parse_spec(spec)
    env = os.environ if env is None else env
    p = PROVIDERS[spec.provider]
    base_url = p.base_url or (env.get(p.base_url_env) or "").strip()
    saved = {}
    if not base_url and p.name == "kaggle":
        saved = saved_endpoint(env.get("RIE_KAGGLE_ENDPOINT_FILE"))
        base_url = saved.get("url", "")
    if not base_url:
        raise ConfigError(f"{p.base_url_env} is not set and no saved endpoint: start the server with "
                          f"`rie_eval kaggle up` (see rie_eval/llm/KAGGLE.md)")
    if p.base_url is None:
        base_url = normalize_tunnel_url(base_url)
    api_key = (env.get(p.key_env) or "").strip() or None
    if p.key_required and not api_key:
        raise ConfigError(f"{p.key_env} is not set (needed for {p.name})")
    model = (spec.model or ((env.get(p.model_env) or "").strip() if p.model_env else "")
             or saved.get("model") or p.default_model)
    return Resolved(p, base_url, api_key, model or None)


def saved_endpoint(path):
    """The endpoint `rie_eval kaggle up` wrote: {"url", "model", "session", ...}."""
    if not path or not Path(path).is_file():
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}
