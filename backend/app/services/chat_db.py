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
        repo_ids TEXT,
        title TEXT
    )
    """)

    # Older databases were created before titles existed, so add the column
    # in place rather than forcing users to drop their chat history.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(chats)")}
    if "title" not in columns:
        conn.execute("ALTER TABLE chats ADD COLUMN title TEXT")

    conn.commit()

def save_chat(chat_id, messages, repo_ids, title=None):
    conn.execute(
        "INSERT OR REPLACE INTO chats (id, messages, repo_ids, title) VALUES (?, ?, ?, ?)",
        (chat_id, json.dumps(messages), json.dumps(repo_ids), title)
    )
    conn.commit()

def get_all_chats():
    rows = conn.execute("SELECT id, messages, repo_ids, title FROM chats").fetchall()

    return [
        {
            "id": r[0],
            "messages": json.loads(r[1]),
            "repo_ids": json.loads(r[2]) if r[2] else [],
            "title": r[3] or ""
        }
        for r in rows
    ]

def get_chat(chat_id):
    row = conn.execute(
        "SELECT messages, repo_ids, title FROM chats WHERE id=?",
        (chat_id,)
    ).fetchone()

    if row:
        return {
            "messages": json.loads(row[0]),
            "repo_ids": json.loads(row[1]) if row[1] else [],
            "title": row[2] or ""
        }
    return {
        "messages": [],
        "repo_ids": [],
        "title": ""
    }

def delete_chat(chat_id):
    conn.execute("DELETE FROM chats WHERE id=?", (chat_id,))
    conn.commit()
