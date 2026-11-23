"""Single place that decides which chat model backs the graph nodes.

LLM_PROVIDER selects the backend:
  gemini (default, also when unset) - needs GOOGLE_API_KEY
  groq                              - needs GROQ_API_KEY; GROQ_MODEL defaults to
                                      openai/gpt-oss-120b (was llama-3.3-70b-versatile
                                      before the provider switch moved here)
  colab                             - needs COLAB_BASE_URL (OpenAI-compatible vLLM endpoint)
"""
import os

from dotenv import load_dotenv

load_dotenv()

PROVIDERS = ("gemini", "groq", "colab")
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def _groq_model():
    return os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL


def _groq_is_gpt_oss():
    """gpt-oss models are the Groq models here that accept reasoning_effort
    and json_schema structured output. Others (e.g. llama-3.3-70b-versatile)
    reject both with HTTP 400."""
    return "gpt-oss" in _groq_model().lower()


def get_provider():
    provider = (os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown LLM_PROVIDER={provider!r}; expected one of {', '.join(PROVIDERS)}."
        )
    return provider


def get_llm(colab_max_tokens=512):
    """Build the chat model for the configured provider.

    colab_max_tokens caps output on the small Colab model, which otherwise can
    ramble past the tunnel timeout. Groq keeps a fixed 2048 because gpt-oss
    spends part of max_tokens on reasoning before any visible content.
    """
    provider = get_provider()

    if provider == "groq":
        from langchain_groq import ChatGroq

        kwargs = {}
        if _groq_is_gpt_oss():
            # Reasoning tokens count against max_tokens; "low" leaves room for
            # the visible answer instead of ending with finish_reason=length.
            kwargs["reasoning_effort"] = "low"

        return ChatGroq(
            model=_groq_model(),
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0,
            max_tokens=2048,
            timeout=100,
            **kwargs,
        )

    if provider == "colab":
        base_url = os.getenv("COLAB_BASE_URL")
        if not base_url:
            raise RuntimeError(
                "LLM_PROVIDER=colab but COLAB_BASE_URL is not set. Point it at the "
                "Colab vLLM tunnel URL (ending in /v1)."
            )

        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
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

    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=os.getenv("GOOGLE_API_KEY"))


def structured_output_kwargs():
    """Extra kwargs for with_structured_output on the configured provider.

    Groq gpt-oss gets json_schema (strict schema output); every other model uses
    LangChain's default tool-calling method, which llama-3.3 on Groq supports.
    """
    if get_provider() == "groq" and _groq_is_gpt_oss():
        return {"method": "json_schema"}
    return {}
