from typing import TypedDict, List, Dict, Any

class GraphState(TypedDict):
    query: str
    repo_ids: List[str]
    selected_repos: List[str]
    query_type: str
    retrieved_chunks: List[Dict]
    answer: str
    chat_history: List[Dict]
    detected_file: str
    repo_scores: Dict[str, float]
    route_action: str
    rewritten_query: str
    telemetry: Dict[str, Any]