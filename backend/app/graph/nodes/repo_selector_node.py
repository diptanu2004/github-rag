from ....data.repos.repos_manager import load_registry
from ...services.embedding_service import embed_query
import time

def cosine_similarity(a, b):
    return sum(x*y for x, y in zip(a, b))

def select_repos(query, repos):
    query_emb = embed_query(query)

    scores = []

    for repo in repos:
        score = cosine_similarity(query_emb, repo["embedding"])
        scores.append((repo["repo_id"], score))

    scores.sort(key=lambda x: x[1], reverse=True)

    return [r[0] for r in scores[:2]], scores[:2]  # top 2 repos

def repo_selector_node(state):
    start_time = time.perf_counter()
    query = state.get("rewritten_query") or state["query"]
    
    # 🔥 if user already selected repos → DO NOT override
    if state.get("selected_repos"):
        selected_repo_ids = state["selected_repos"]
        repo_scores = []
    else:
        # 🔹 load registry
        repos = load_registry()["repos"]

        # 🔹 filter indexed repos
        indexed_repos = [r for r in repos if r["indexed"]]

        if not indexed_repos:
            raise Exception("No indexed repositories found")

        # 🔹 select relevant repos
        selected_repo_ids, repo_scores = select_repos(query, indexed_repos)

    # 🔹 detect query type
    q = query.lower()

    if any(k in q for k in ["what", "how", "setup", "install"]):
        query_type = "doc"
    elif any(k in q for k in ["function", "code", "implement", ".py", ".js", ".ipynb", "file", "notebook"]):
        query_type = "code"
    else:
        query_type = "mixed"

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    
    telemetry = state.get("telemetry", {})
    if "timing" not in telemetry:
        telemetry["timing"] = {}
    telemetry["timing"]["repo_selector_ms"] = elapsed_ms
    
    if "retrieval" not in telemetry:
        telemetry["retrieval"] = {}
    telemetry["retrieval"]["query"] = query
    telemetry["retrieval"]["repositories"] = selected_repo_ids

    return {
        **state,
        "selected_repos": selected_repo_ids,   # ✅ correct
        "query_type": query_type,
        "repo_scores": repo_scores,
        "telemetry": telemetry
    }