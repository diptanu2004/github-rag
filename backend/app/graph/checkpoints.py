"""The LangGraph checkpointer (per-chat conversation memory), kept apart from
the graph so routes can manage threads without importing the nodes."""
import os
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DB_PATH = os.path.join(BASE_PATH, "data", "graph_checkpoints.db")

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn)


def thread_id(client_id, chat_id):
    """Memory is keyed by client as well as chat, so knowing another browser's
    chat id isn't enough to continue (or read back) its conversation."""
    return f"{client_id}:{chat_id}"


def delete_thread(client_id, chat_id):
    checkpointer.delete_thread(thread_id(client_id, chat_id))
