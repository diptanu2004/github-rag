import os
from contextlib import nullcontext

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..graph.checkpoints import thread_id
from ..graph.graph_builder import build_graph
from ..graph.state import GraphState
from ..services.chat_db import owns_chat
from ..services.deployment import client_id, llm_settings, rate_limit
from ..services.llm_factory import (
    LLMCallError,
    classify_llm_error,
    current_settings,
    scrub_key,
    use_llm_settings,
)
from ...data.repos.repos_manager import load_registry

router = APIRouter()


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    chat_id: str = Field(default="default", min_length=1, max_length=64)
    repo_ids: list[str] = Field(default=[], max_length=20)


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


def _error(status, message, **extra):
    return JSONResponse(status_code=status, content={"error": message, **extra})


@router.post("/")
def chat(req: ChatRequest, request: Request, client: str = Depends(client_id)):
    rate_limit("chat", request, limit=int(os.getenv("CHAT_RATE_PER_MIN", "20")), window_s=60)
    byok = llm_settings(request)  # 401/400 before any work if the key is missing or malformed

    if not owns_chat(client, req.chat_id):
        raise HTTPException(status_code=403, detail="That chat id belongs to another browser.")

    # Only repos that are still indexed: a chat can outlive a deleted repo.
    indexed = get_indexed_repo_ids()
    if req.repo_ids:
        repo_ids = [r for r in req.repo_ids if r in indexed]
        if not repo_ids:
            return _error(400, "None of this chat's repositories are indexed any more. Pick another repo.")
    else:
        repo_ids = indexed
    if not repo_ids:
        return _error(400, "No indexed repos found. Index a repository first.")

    with use_llm_settings(byok) if byok else nullcontext():
        settings = current_settings()
        if settings.provider != "colab" and not settings.api_key:
            return _error(*classify_llm_error(RuntimeError("no key"), settings))

        graph = build_graph()
        config = {"configurable": {"thread_id": thread_id(client, req.chat_id)}}

        if not graph.get_state(config).values:
            # First message: initialize the empty structure
            state: GraphState = {
                "query": req.query,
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
            # Continuing conversation: LangGraph merges these over the previous
            # checkpoint. The repos come along so ones added or removed in the
            # chat since the first message take effect. Telemetry is replaced.
            state = {
                "query": req.query,
                "repo_ids": repo_ids,
                "selected_repos": repo_ids,
                "telemetry": fresh_telemetry()
            }

        try:
            result = graph.invoke(state, config=config)
        except LLMCallError as e:
            status, message = classify_llm_error(e.original, settings)
            print(f"❌ LLM call failed ({status}): {scrub_key(str(e), settings)}")
            return _error(status, message)

    telemetry = result.get("telemetry", {})

    # Generation exhausted its retries and returned a placeholder rather than an
    # answer. Returning 200 here would let an evaluation run record a non-answer
    # as a success, so surface it as an upstream failure instead.
    if telemetry.get("generation_error"):
        status = telemetry.get("generation_error_status", 503)
        return _error(
            503 if status == 502 else status,
            telemetry.get("generation_error_message") or telemetry["generation_error"],
            answer=result["answer"],
            selected_repos=result.get("selected_repos", []),
            telemetry=telemetry,
        )

    return {
        "answer": result["answer"],
        "selected_repos": result.get("selected_repos", []),
        "telemetry": telemetry
    }
