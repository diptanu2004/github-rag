from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from typing import Literal

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

class RouterDecision(BaseModel):
    action: Literal["reuse_context", "retrieve", "rewrite_and_retrieve"] = Field(
        description="The action to take for the user's query."
    )

def conversation_router_node(state):
    query = state["query"]
    history = state.get("chat_history", [])
    
    # Circuit breaker for empty history
    if not history:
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
    
    structured_llm = llm.with_structured_output(RouterDecision)
    decision = structured_llm.invoke(prompt)
    
    print(f"ROUTER DECISION: {decision.action}")
    
    return {
        **state,
        "route_action": decision.action,
        "rewritten_query": ""  # Always reset by default
    }
