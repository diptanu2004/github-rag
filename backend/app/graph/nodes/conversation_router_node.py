from pydantic import BaseModel, Field
from typing import Literal
import time

from ...services.llm_factory import get_llm, invoke_llm, structured_output_kwargs
from ...services.source_paths import redact_local_paths


class RouterDecision(BaseModel):
    action: Literal["reuse_context", "retrieve", "rewrite_and_retrieve"] = Field(
        description="The action to take for the user's query."
    )

def conversation_router_node(state):
    print("\n--- ENTERING conversation_router_node ---")
    query = state["query"]
    history = state.get("chat_history", [])
    
    # Circuit breaker for empty history
    if not history:
        print("Empty history, returning 'retrieve'")
        return {
            **state,
            "route_action": "retrieve",
            "rewritten_query": ""
        }
        
    # Older turns can hold absolute local paths; keep them away from the provider.
    history_text = redact_local_paths("\n".join([f"{m['role']}: {m['content']}" for m in history[-5:]]))
    
    prompt = f"""You are a conversation router for a GitHub repository retrieval system.
    
    Analyze the conversation history and the latest user query to decide the next step.
    
    Options:
    1. "reuse_context": The user's query is a follow-up asking for clarification, explanation, or summary of the previous answer. No new information is needed.
    2. "retrieve": The user asks a completely new question that requires looking up new code or documentation.
    3. "rewrite_and_retrieve": The user's query requires new information, but is context-dependent on previous messages (e.g. "what happens after that function?").
    
    Chat History:
    {history_text}
    
    Latest Query:
    {query}
    """
    
    start_time = time.perf_counter()
    print("Calling LLM in conversation router...")
    # Built per request: the model and key can be the visitor's own (BYOK).
    # The router only emits a short structured decision.
    llm = get_llm(colab_max_tokens=512)
    structured_llm = llm.with_structured_output(RouterDecision, **structured_output_kwargs())
    decision = invoke_llm(structured_llm, prompt)
    
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    print(f"ROUTER DECISION: {decision.action} ({elapsed_ms:.1f}ms)")
    
    telemetry = state.get("telemetry", {})
    if "timing" not in telemetry:
        telemetry["timing"] = {}
    telemetry["timing"]["router_ms"] = elapsed_ms
    telemetry["router_action"] = decision.action
    
    return {
        **state,
        "route_action": decision.action,
        "rewritten_query": "",  # Always reset by default
        "telemetry": telemetry
    }
