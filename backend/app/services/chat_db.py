import sqlite3
import json
import os

BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DB_PATH = os.path.join(BASE_PATH, "data/chats.db")

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

conn = sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    conn.execute("""
    CREATE TABLE IF NOT EXISTS chats (
        id TEXT PRIMARY KEY,
        messages TEXT,
        repo_ids TEXT
    )
    """)
    conn.commit()

def save_chat(chat_id, messages, repo_ids):
    conn.execute(
        "INSERT OR REPLACE INTO chats (id, messages, repo_ids) VALUES (?, ?, ?)",
        (chat_id, json.dumps(messages), json.dumps(repo_ids))
    )
    conn.commit()

def get_all_chats():
    rows = conn.execute("SELECT id, messages, repo_ids FROM chats").fetchall()

    return [
        {
            "id": r[0],
            "messages": json.loads(r[1]),
            "repo_ids": json.loads(r[2]) if r[2] else []
        }
        for r in rows
    ]

def get_chat(chat_id):
    row = conn.execute(
        "SELECT messages, repo_ids FROM chats WHERE id=?",
        (chat_id,)
    ).fetchone()

    if row:
        return {
            "messages": json.loads(row[0]),
            "repo_ids": json.loads(row[1]) if row[1] else []
        }
    return {
        "messages": [],
        "repo_ids": []
    }

def delete_chat(chat_id):
    conn.execute("DELETE FROM chats WHERE id=?", (chat_id,))
    conn.commit()
