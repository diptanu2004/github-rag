"""Single place that decides which chat model backs the graph nodes.

Two sources of settings, in this order:

1. **Bring your own key (BYOK).** A request can carry a provider, an API key and
   a model in headers. The chat route turns them into LLMSettings and activates
   them with `use_llm_settings` for the length of that request. They live in a
   context variable only, never in graph state, checkpoints or logs, so a
   visitor's key is gone when the request ends.
2. **Server configuration** (`.env`), for local use. LLM_PROVIDER selects:
     gemini (default, also when unset) - needs GOOGLE_API_KEY (GEMINI_MODEL optional)
     groq                              - needs GROQ_API_KEY; GROQ_MODEL defaults to
                                         openai/gpt-oss-120b
     colab                             - needs COLAB_BASE_URL (OpenAI-compatible vLLM
                                         endpoint); never available through BYOK
"""
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

PROVIDERS = ("gemini", "groq", "colab")
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _model_list(env_name, default):
    raw = os.getenv(env_name)
    models = [m.strip() for m in raw.split(",") if m.strip()] if raw else []
    return models or default


def byok_providers():
    """Providers a visitor can bring a key for, with the models they may pick
    (the first is the default). Override the lists with BYOK_GEMINI_MODELS /
    BYOK_GROQ_MODELS (comma-separated) when providers retire models."""
    return {
        "gemini": {
            "label": "Google Gemini",
            "models": _model_list("BYOK_GEMINI_MODELS",
                                  [DEFAULT_GEMINI_MODEL, "gemini-2.5-flash-lite", "gemini-2.5-pro"]),
            "key_url": "https://aistudio.google.com/apikey",
        },
        "groq": {
            "label": "Groq",
            "models": _model_list("BYOK_GROQ_MODELS",
                                  [DEFAULT_GROQ_MODEL, "openai/gpt-oss-20b", "llama-3.3-70b-versatile"]),
            "key_url": "https://console.groq.com/keys",
        },
    }


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    # repr=False keeps the key out of logs, tracebacks and error messages.
    api_key: str | None = field(default=None, repr=False)
    user_supplied: bool = False


_request_settings: ContextVar[LLMSettings | None] = ContextVar("llm_settings", default=None)


@contextmanager
def use_llm_settings(settings):
    """Make `settings` the model configuration for code run inside the block
    (LangGraph copies the context into the threads that run nodes)."""
    token = _request_settings.set(settings)
    try:
        yield settings
    finally:
        _request_settings.reset(token)


def get_provider():
    provider = (os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown LLM_PROVIDER={provider!r}; expected one of {', '.join(PROVIDERS)}."
        )
    return provider


def server_settings():
    provider = get_provider()
    if provider == "groq":
        return LLMSettings("groq", os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL, os.getenv("GROQ_API_KEY"))
    if provider == "colab":
        return LLMSettings("colab", "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
    return LLMSettings("gemini", os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL, os.getenv("GOOGLE_API_KEY"))


def current_settings():
    """The visitor's settings inside a BYOK request, else the server's."""
    return _request_settings.get() or server_settings()


def _is_gpt_oss(settings):
    """gpt-oss models are the Groq models here that accept reasoning_effort
    and json_schema structured output. Others (e.g. llama-3.3-70b-versatile)
    reject both with HTTP 400."""
    return settings.provider == "groq" and "gpt-oss" in settings.model.lower()


def get_llm(colab_max_tokens=512, settings=None):
    """Build the chat model for `settings` (default: current_settings()).

    colab_max_tokens caps output on the small Colab model, which otherwise can
    ramble past the tunnel timeout. Groq keeps a fixed 2048 because gpt-oss
    spends part of max_tokens on reasoning before any visible content.
    Building a model is cheap and makes no network call, so nodes build one per
    request rather than share one across visitors.
    """
    settings = settings or current_settings()

    if settings.provider == "groq":
        from langchain_groq import ChatGroq

        kwargs = {}
        if _is_gpt_oss(settings):
            # Reasoning tokens count against max_tokens; "low" leaves room for
            # the visible answer instead of ending with finish_reason=length.
            kwargs["reasoning_effort"] = "low"

        return ChatGroq(
            model=settings.model,
            api_key=settings.api_key,
            temperature=0,
            max_tokens=2048,
            timeout=100,
            max_retries=1,
            **kwargs,
        )

    if settings.provider == "colab":
        base_url = os.getenv("COLAB_BASE_URL")
        if not base_url:
            raise RuntimeError(
                "LLM_PROVIDER=colab but COLAB_BASE_URL is not set. Point it at the "
                "Colab vLLM tunnel URL (ending in /v1)."
            )

        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.model,
            base_url=base_url,
            api_key="dummy",
            temperature=0,
            max_tokens=colab_max_tokens,
            # The Cloudflare quick tunnel in front of the Colab GPU returns a 524
            # after 120s. Give up just inside that so the failure is an ordinary
            # client timeout, not an opaque proxy error.
            timeout=100,
            max_retries=1,
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=settings.model, api_key=settings.api_key, max_retries=1)


def structured_output_kwargs(settings=None):
    """Extra kwargs for with_structured_output on the current provider.

    Groq gpt-oss gets json_schema (strict schema output); every other model uses
    LangChain's default tool-calling method, which llama-3.3 on Groq supports.
    """
    if _is_gpt_oss(settings or current_settings()):
        return {"method": "json_schema"}
    return {}


# ---------------------------------------------------------------------------
# Provider errors -> what to tell the visitor

class LLMCallError(RuntimeError):
    """A model call failed. Raised by nodes that can't degrade gracefully, so
    the route can answer with the provider's problem (bad key, quota) rather
    than a generic 500. `original` is the provider's exception."""

    def __init__(self, original):
        super().__init__(f"{type(original).__name__}: {original}")
        self.original = original


def invoke_llm(runnable, prompt):
    try:
        return runnable.invoke(prompt)
    except Exception as e:
        raise LLMCallError(e) from e


_AUTH_MARKERS = ("api key not valid", "api_key_invalid", "invalid api key", "invalid_api_key",
                 "incorrect api key", "unauthorized", "permission_denied", "permission denied",
                 "authentication")
_QUOTA_MARKERS = ("rate limit", "rate_limit", "quota", "resource_exhausted", "resource exhausted",
                  "too many requests")
_MODEL_MARKERS = ("model_not_found", "model not found", "does not exist", "is not found",
                  "decommissioned", "not supported for generatecontent")


def classify_llm_error(error, settings=None):
    """-> (http_status, message for the visitor). Never includes the key."""
    settings = settings or current_settings()
    status = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
    text = str(error).lower()
    label = byok_providers().get(settings.provider, {}).get("label", settings.provider)

    if settings.provider != "colab" and not settings.api_key:
        return 401, f"No {label} API key is set. Add yours in Settings."
    if status in (401, 403) or any(m in text for m in _AUTH_MARKERS):
        return 401, f"{label} rejected the API key. Check it in Settings."
    if status == 429 or any(m in text for m in _QUOTA_MARKERS):
        return 429, f"{label} rate limit or quota reached for this key. Wait a minute or use another key."
    if status == 404 or any(m in text for m in _MODEL_MARKERS):
        return 400, f"{label} doesn't offer the model {settings.model!r} to this key. Pick another in Settings."
    return 502, f"The {label} request failed ({type(error).__name__}). Please retry."


def scrub_key(text, settings=None):
    """Remove the active key from text that is about to leave the server."""
    settings = settings or current_settings()
    if text and settings.api_key and len(settings.api_key) >= 8:
        return str(text).replace(settings.api_key, "***")
    return text
