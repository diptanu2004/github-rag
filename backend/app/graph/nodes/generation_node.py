from langchain_core.prompts import PromptTemplate

from ...services.context_service import (
    estimate_tokens,
    fit_to_budget,
    CONTEXT_TOKEN_BUDGET,
    MODEL_CONTEXT_TOKENS,
)
from ...services.llm_factory import classify_llm_error, get_llm, scrub_key
from ...services.source_paths import display_path, display_repo, redact_local_paths, repo_index
from ...services.answer_safety import strip_markdown_images

# Built per request, not at import or once: importing the graph shouldn't need
# provider credentials, each visitor can bring their own key (BYOK), and an
# evaluation run passes its own model (generation_node(state, llm=...)).
def _default_llm():
    # Observed real answers peak around 1330 tokens; without a cap the small
    # quantised Colab model can ramble past any client timeout.
    return get_llm(colab_max_tokens=1536)

# Phrases providers use when a prompt is too long:
#   vLLM / OpenAI: "This model's maximum context length is ...", code context_length_exceeded
#   Groq:          "Please reduce the length of the messages or completion."
#   Gemini:        "The input token count (...) exceeds the maximum number of tokens allowed"
_CONTEXT_LENGTH_MARKERS = (
    "context length",
    "context_length",
    "maximum context",
    "context window",
    "reduce the length",
    "input token count",
    "too many tokens",
    "token limit",
    "prompt is too long",
)


def _is_context_length_error(err):
    """True when the model rejected the prompt for being too long.

    Only these are worth retrying with less context. Anything else, including
    other HTTP 400s (bad key, unsupported parameter, unknown model), timeouts
    and 5xx errors, would just fail again and double how long the request hangs.
    """
    if getattr(err, "code", None) == "context_length_exceeded":
        return True
    msg = str(err).lower()
    return any(marker in msg for marker in _CONTEXT_LENGTH_MARKERS)

def generation_node(state, llm=None):
    """`llm` (anything with .invoke(prompt) -> object with .content) overrides the
    configured provider; the graph calls this with the state only."""
    print("\n--- ENTERING generation_node ---")
    import time
    start_time = time.perf_counter()
    query = state["query"]
    docs = state["retrieved_chunks"]
    history = state.get("chat_history", [])

    # 🔥 format chat history. Turns saved before paths were made relative can
    # still hold absolute ones, so scrub them rather than show them to the model.
    history_text = redact_local_paths("\n".join([
        f"{m['role']}: {m['content']}" for m in history[-5:]
    ]))

    # 🔥 format retrieved context, capped by tokens rather than by chunk count.
    # merge_node already budgets, but a reuse_context turn reaches generation
    # straight from the checkpoint and never passes through it.
    history_tokens = estimate_tokens(history_text)
    budget = max(CONTEXT_TOKEN_BUDGET - history_tokens, MODEL_CONTEXT_TOKENS // 10)

    # Repo names and repo-relative paths: the model cites what it is shown, so an
    # absolute path here ends up in the answer.
    repos = repo_index()

    def format_docs(selected):
        return "\n\n".join([
            f"[Repo: {display_repo(d['metadata'].get('repo_id'), repos)}] "
            f"[File: {display_path(d['metadata'], repos)}] "
            f"(Lines {d['metadata'].get('start_line', '?')}-{d['metadata'].get('end_line', '?')})\n"
            f"{d['content']}"
            for d in selected
        ])

    fitted, context_tokens, dropped = fit_to_budget(docs, budget=budget)
    formatted_docs = format_docs(fitted)

    if dropped:
        print(f"⚠️ generation: dropped {dropped} chunk(s) to stay inside the {budget} token budget")

    prompt = PromptTemplate(
        input_variables=["query", "docs", "history"],
        template="""
You are a senior software engineer assistant.

Use the provided context to answer the question accurately.

If the answer is not in the context, say you don't know.

If you can provide code examples, do so.

Also include code snippets from the retrieved context if relevant, and cite the source file and repo,
using the file path exactly as given in [File: ...].

FORMAT YOUR RESPONSE IN CLEAN MARKDOWN:
- Use headings (##, ###)
- Use bullet points where needed
- Use code blocks (```python) for code
- Keep it structured and readable

If the answer involves code explanation:
- First explain briefly
- Then show code snippets if relevant

When including code:
- Always use proper markdown code blocks
- Use ```python or appropriate language
- Keep code separate from explanation

Chat History:
{history}

Context:
{docs}

Question:
{query}

Answer:
"""
    )

    def call_llm(docs_text):
        final_prompt = prompt.invoke({
            "query": query,
            "docs": docs_text,
            "history": history_text
        })
        prompt_text = final_prompt.to_string()
        print(f"Calling LLM in generation_node (~{estimate_tokens(prompt_text)} prompt tokens)...")
        # Built here, inside the caller's try, so a provider misconfiguration
        # becomes the usual "could not generate" answer rather than a raw 500.
        model = llm if llm is not None else _default_llm()
        return model.invoke(prompt_text), estimate_tokens(prompt_text)

    def failed(error, degraded):
        print(f"❌ generation failed: {type(error).__name__}: {error}")
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        telemetry = state.get("telemetry", {})
        telemetry.setdefault("timing", {})["generation_ms"] = elapsed_ms
        telemetry["generation_error"] = scrub_key(f"{type(error).__name__}: {error}")
        # What the chat route tells the visitor (a rejected key, a quota, ...).
        status, message = classify_llm_error(error)
        telemetry["generation_error_status"] = status
        telemetry["generation_error_message"] = message
        telemetry["generation_degraded"] = degraded

        return {
            **state,
            "answer": (
                "I could not generate an answer for this question because the "
                "language model request failed. Please retry."
            ),
            "chat_history": history,
            "telemetry": telemetry
        }

    degraded = False

    try:
        response, prompt_tokens = call_llm(formatted_docs)
    except Exception as first_error:
        if not _is_context_length_error(first_error) or len(fitted) <= 1:
            return failed(first_error, degraded=False)

        # The serving model rejected an oversized prompt. Halve the context and
        # retry once so the request degrades to a shorter answer instead of failing.
        print(f"⚠️ prompt too long ({type(first_error).__name__}: {first_error}). Retrying with half the context.")
        degraded = True
        halved = fitted[:max(1, len(fitted) // 2)]

        try:
            response, prompt_tokens = call_llm(format_docs(halved))
            fitted = halved
        except Exception as second_error:
            return failed(second_error, degraded=True)

    print("LLM generation finished!")

    # No local paths, and no images: an image would load by itself in any client
    # that renders the answer, and injected repo text can choose its URL.
    answer = strip_markdown_images(redact_local_paths(response.content))
    updated_history = history + [
        {"role": "user", "content": query},
        {"role": "assistant", "content": answer}
    ]

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    telemetry = state.get("telemetry", {})
    if "timing" not in telemetry:
        telemetry["timing"] = {}
    telemetry["timing"]["generation_ms"] = elapsed_ms
    telemetry["prompt_tokens_estimated"] = prompt_tokens
    telemetry["context_tokens"] = context_tokens
    telemetry["context_chunks"] = len(fitted)
    telemetry["generation_degraded"] = degraded
    for key in ("generation_error", "generation_error_status", "generation_error_message"):
        telemetry.pop(key, None)

    # Let's also calculate the total graph time since router_ms or by a final pass?
    # Actually total request latency is best measured outside graph or at the end.

    return {
        **state,
        "answer": answer,
        "chat_history": updated_history,
        "telemetry": telemetry
    }