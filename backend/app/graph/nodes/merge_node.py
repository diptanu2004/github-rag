def merge_node(state):
    chunks = state["retrieved_chunks"]

    # simple ranking: prioritize README + shorter distance
    ranked = sorted(
        chunks,
        key=lambda c: (
            c["metadata"].get("is_readme", False),
        ),
        reverse=True
    )

    state["retrieved_chunks"] = ranked[:6]
    return state