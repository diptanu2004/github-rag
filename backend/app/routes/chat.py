from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ..graph.graph_builder import build_graph
from ..graph.state import GraphState
from ...data.repos.repos_manager import load_registry

router = APIRouter()

class ChatRequest(BaseModel):
    query: str
    chat_id: str = "default"
    repo_ids: list[str] = []

def fresh_telemetry():
    """Per-turn telemetry. Never carried over from the checkpoint: nodes only add
    keys, so a reused dict would report the previous turn's retrieval, timings
    and errors on turns that skip those nodes."""
    return {
        "timing": {},
        "retrieval": {
            "query": "",
            "repositories": [],
            "documents": []
        },
        "router_action": "",
        "retrieval_performed": False
    }

def get_indexed_repo_ids():
    data = load_registry()
    return [r["repo_id"] for r in data["repos"] if r.get("indexed")]

@router.post("/")
def chat(req: ChatRequest):
    query = req.query
    repo_ids = req.repo_ids
    
    print("REQ repo_ids:", req.repo_ids)
     
    if not repo_ids:
        repo_ids = get_indexed_repo_ids()

    if not repo_ids:
        return {"error": "No indexed repos found"}

    graph = build_graph()
    config = {
        "configurable": {
            "thread_id": req.chat_id
        }
    }

    # Check if this thread already has persistent state
    existing_state = graph.get_state(config)

    if not existing_state.values:
        # First message: initialize the empty structure
        state: GraphState = {
            "query": query,
            "repo_ids": repo_ids,
            "selected_repos": repo_ids,
            "retrieved_chunks": [],
            "query_type": "mixed",
            "chat_history": [],
            "answer": "",
            "detected_file": "",
            "repo_scores": {},
            "route_action": "",
            "rewritten_query": "",
            "telemetry": fresh_telemetry()
        }
    else:
        # Continuing conversation: pass the new query; LangGraph merges it over
        # the previous checkpoint. Telemetry is replaced, not inherited.
        state = {
            "query": query,
            "telemetry": fresh_telemetry()
        }

    result = graph.invoke(
        state,
        config=config
    )

    telemetry = result.get("telemetry", {})

    # Generation exhausted its retries and returned a placeholder rather than an
    # answer. Returning 200 here would let an evaluation run record a non-answer
    # as a success, so surface it as an upstream failure instead.
    if telemetry.get("generation_error"):
        return JSONResponse(
            status_code=503,
            content={
                "answer": result["answer"],
                "error": telemetry["generation_error"],
                "selected_repos": result.get("selected_repos", []),
                "telemetry": telemetry,
            },
        )

    return {
        "answer": result["answer"],
        "selected_repos": result.get("selected_repos", []),
        "telemetry": telemetry
    }