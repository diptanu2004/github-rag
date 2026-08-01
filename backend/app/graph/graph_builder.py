from langgraph.graph import StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import os

from .state import GraphState
from .nodes.router_node import router_node
from .nodes.retrieval_node import retrieval_node
from .nodes.merge_node import merge_node
from .nodes.generation_node import generation_node


BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DB_PATH = os.path.join(BASE_PATH, "data", "graph_checkpoints.db")

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn)


def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("router", router_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("merge", merge_node)
    graph.add_node("generation", generation_node)

    graph.set_entry_point("router")

    graph.add_edge("router", "retrieval")
    graph.add_edge("retrieval", "merge")
    graph.add_edge("merge", "generation")

    return graph.compile(checkpointer=checkpointer)