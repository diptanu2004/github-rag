from pydantic import BaseModel, Field
from typing import Literal
import time

from ...services.llm_factory import get_llm, structured_output_kwargs

# The router only emits a short structured decision.
llm = get_llm(colab_max_tokens=512)

STRUCTURED_KWARGS = structured_output_kwargs()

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
        
    history_text = "\n".join([f"{m['role']}: {m['content']}" for m in history[-5:]])
    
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
    structured_llm = llm.with_structured_output(RouterDecision, **STRUCTURED_KWARGS)
    decision = structured_llm.invoke(prompt)
    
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
