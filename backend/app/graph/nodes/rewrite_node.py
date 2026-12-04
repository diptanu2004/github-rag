from pydantic import BaseModel, Field
import time

from ...services.llm_factory import get_llm, invoke_llm, structured_output_kwargs
from ...services.source_paths import redact_local_paths


class RewriteDecision(BaseModel):
    rewritten_query: str = Field(description="The standalone rewritten query.")

def rewrite_node(state):
    query = state["query"]
    history = state.get("chat_history", [])
    
    # Older turns can hold absolute local paths; keep them away from the provider.
    history_text = redact_local_paths("\n".join([f"{m['role']}: {m['content']}" for m in history[-5:]]))
    
    prompt = f"""You are a query rewriting agent. Your ONLY job is to take a follow-up user query and rewrite it into a standalone query that can be used for vector retrieval.
    Do not answer the query. Just provide the rewritten string.
    
    Example:
    History:
    user: How does indexing work?
    assistant: Indexing works by loading the repository and splitting it.
    
    Latest Query: What happens after that?
    Rewritten: What happens after loading and splitting the repository in indexing?
    
    Chat History:
    {history_text}
    
    Latest Query:
    {query}
    """
    
    start_time = time.perf_counter()
    # Built per request: the model and key can be the visitor's own (BYOK).
    # The rewriter only emits a single rewritten query.
    llm = get_llm(colab_max_tokens=512)
    structured_llm = llm.with_structured_output(RewriteDecision, **structured_output_kwargs())
    result = invoke_llm(structured_llm, prompt)
    
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    print(f"REWRITTEN QUERY: {result.rewritten_query} ({elapsed_ms:.1f}ms)")
    
    telemetry = state.get("telemetry", {})
    if "timing" not in telemetry:
        telemetry["timing"] = {}
    telemetry["timing"]["rewrite_ms"] = elapsed_ms
    
    # Update telemetry retrieval info safely
    if "retrieval" not in telemetry:
        telemetry["retrieval"] = {}
    telemetry["retrieval"]["rewritten_query"] = result.rewritten_query
    
    return {
        **state,
        "rewritten_query": result.rewritten_query,
        "telemetry": telemetry
    }
