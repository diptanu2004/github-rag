from langgraph.graph import StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import os

from .state import GraphState
from .nodes.repo_selector_node import repo_selector_node
from .nodes.retrieval_node import retrieval_node
from .nodes.merge_node import merge_node
from .nodes.generation_node import generation_node
from .nodes.conversation_router_node import conversation_router_node
from .nodes.rewrite_node import rewrite_node
import os
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DB_PATH = os.path.join(BASE_PATH, "data", "graph_checkpoints.db")

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn)

def route_after_conversation(state):
    action = state.get("route_action", "retrieve")
    if action == "reuse_context":
        return "generation"
    elif action == "rewrite_and_retrieve":
        return "rewrite"
    else:
        return "repo_selector"

def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("conversation_router", conversation_router_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("repo_selector", repo_selector_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("merge", merge_node)
    graph.add_node("generation", generation_node)

    graph.set_entry_point("conversation_router")

    graph.add_conditional_edges(
        "conversation_router", 
        route_after_conversation,
        {
            "generation": "generation",
            "rewrite": "rewrite",
            "repo_selector": "repo_selector"
        }
    )

    graph.add_edge("rewrite", "repo_selector")
    graph.add_edge("repo_selector", "retrieval")
    graph.add_edge("retrieval", "merge")
    graph.add_edge("merge", "generation")

    return graph.compile(checkpointer=checkpointer)