from ...services.context_service import (
    rank_chunks,
    dedupe_chunks,
    fit_to_budget,
    estimate_tokens,
)
from ...services.source_paths import display_path, redact_local_paths, repo_index


def merge_node(state):
    """Turn the per-repo candidate pool into the context the LLM actually sees.

    Retrieval fetches top_k per repository, so the raw list is ordered by repo
    rather than by relevance. Rank globally by distance, drop chunks already
    covered by a better one, then fill a token budget instead of a fixed count.
    """
    print("\n--- ENTERING merge_node ---")
    chunks = state.get("retrieved_chunks", []) or []

    ranked = rank_chunks(chunks)
    deduped = dedupe_chunks(ranked)
    kept, tokens_used, dropped = fit_to_budget(deduped)

    print(
        f"merge: {len(chunks)} candidates -> {len(deduped)} after dedupe -> "
        f"{len(kept)} in context (~{tokens_used} tokens, {dropped} dropped)"
    )

    telemetry = state.get("telemetry", {})

    if "retrieval" not in telemetry:
        telemetry["retrieval"] = {}

    # What the generator is actually grounded on. The `documents` list above is
    # the pre-merge candidate pool, so grading retrieval on it overstates what
    # reached the model.
    repos = repo_index()
    telemetry["retrieval"]["context_documents"] = [
        {
            "rank": rank,
            "file_path": display_path(c["metadata"], repos),
            "chunk_id": redact_local_paths(c["metadata"].get("chunk_id", "unknown")),
            "symbol": c["metadata"].get("symbol", ""),
            "score": 1.0 - c.get("distance", 1.0),
            "tokens": estimate_tokens(c.get("content", "")),
            "truncated": bool(c["metadata"].get("truncated", False)),
        }
        for rank, c in enumerate(kept, start=1)
    ]
    telemetry["retrieval"]["candidates_considered"] = len(chunks)
    telemetry["retrieval"]["context_tokens"] = tokens_used

    return {
        **state,
        "retrieved_chunks": kept,
        "telemetry": telemetry,
    }
