from fastapi import APIRouter
from pydantic import BaseModel

from ..graph.graph_builder import build_graph
from ..graph.state import GraphState
from ...data.repos.repos_manager import load_registry

router = APIRouter()

class ChatRequest(BaseModel):
    query: str
    chat_id: str = "default"
    repo_ids: list[str] = []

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
            "rewritten_query": ""
        }
    else:
        # Continuing conversation: just pass the updated query
        # LangGraph defaults to merging this over the previous checkpoint
        state = {
            "query": query
        }

    result = graph.invoke(
        state,
        config=config
    )

    return {
        "answer": result["answer"],
        "selected_repos": result.get("selected_repos", [])
    }