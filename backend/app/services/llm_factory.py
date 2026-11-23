"""Single place that decides which chat model backs the graph nodes.

LLM_PROVIDER selects the backend:
  gemini (default, also when unset) - needs GOOGLE_API_KEY
  groq                              - needs GROQ_API_KEY, optional GROQ_MODEL
  colab                             - needs COLAB_BASE_URL (OpenAI-compatible vLLM endpoint)
"""
import os

from dotenv import load_dotenv

load_dotenv()

PROVIDERS = ("gemini", "groq", "colab")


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

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0,
            max_tokens=2048,
            reasoning_effort="low",
            timeout=100,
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
    """Extra kwargs for with_structured_output on the configured provider."""
    return {"method": "json_schema"} if get_provider() == "groq" else {}
