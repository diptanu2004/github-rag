import sqlite3
import json
import os

BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DB_PATH = os.path.join(BASE_PATH, "data/chats.db")

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

conn = sqlite3.connect(DB_PATH, check_same_thread=False)


class ChatOwnershipError(PermissionError):
    """The chat id exists but belongs to another client."""


def init_db():
    conn.execute("""
    CREATE TABLE IF NOT EXISTS chats (
        id TEXT PRIMARY KEY,
        messages TEXT,
        repo_ids TEXT,
        title TEXT,
        client_id TEXT
    )
    """)

    # Older databases predate titles and per-browser scoping; add the columns
    # in place rather than forcing users to drop their chat history.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(chats)")}
    if "title" not in columns:
        conn.execute("ALTER TABLE chats ADD COLUMN title TEXT")
    if "client_id" not in columns:
        conn.execute("ALTER TABLE chats ADD COLUMN client_id TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS chats_client ON chats(client_id)")

    conn.commit()


def _row(r):
    return {
        "id": r[0],
        "messages": json.loads(r[1]),
        "repo_ids": json.loads(r[2]) if r[2] else [],
        "title": r[3] or "",
    }


def adopt_unowned_chats(client_id):
    """Give chats saved before scoping existed to this client. Local use only:
    a public server must never hand old chats to whichever visitor asks first."""
    conn.execute("UPDATE chats SET client_id=? WHERE client_id IS NULL", (client_id,))
    conn.commit()


def save_chat(client_id, chat_id, messages, repo_ids, title=None):
    """Insert or update a chat owned by client_id.

    Raises ChatOwnershipError if another client already owns chat_id, so a
    guessed or copied id can't overwrite someone else's chat.
    """
    cur = conn.execute(
        """
        INSERT INTO chats (id, messages, repo_ids, title, client_id) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            messages=excluded.messages, repo_ids=excluded.repo_ids, title=excluded.title
        WHERE chats.client_id = excluded.client_id
        """,
        (chat_id, json.dumps(messages), json.dumps(repo_ids), title, client_id),
    )
    conn.commit()
    if cur.rowcount == 0:
        raise ChatOwnershipError(chat_id)


def owns_chat(client_id, chat_id):
    """True if the chat is this client's, or doesn't exist yet (free to claim)."""
    row = conn.execute("SELECT client_id FROM chats WHERE id=?", (chat_id,)).fetchone()
    return row is None or row[0] == client_id


def get_all_chats(client_id):
    rows = conn.execute(
        "SELECT id, messages, repo_ids, title FROM chats WHERE client_id=? ORDER BY rowid DESC",
        (client_id,),
    ).fetchall()
    return [_row(r) for r in rows]


def get_chat(client_id, chat_id):
    row = conn.execute(
        "SELECT id, messages, repo_ids, title FROM chats WHERE id=? AND client_id=?",
        (chat_id, client_id),
    ).fetchone()

    if row:
        chat = _row(row)
        chat.pop("id")
        return chat
    return {
        "messages": [],
        "repo_ids": [],
        "title": ""
    }


def delete_chat(client_id, chat_id):
    """-> True if a chat of this client was deleted."""
    cur = conn.execute("DELETE FROM chats WHERE id=? AND client_id=?", (chat_id, client_id))
    conn.commit()
    return cur.rowcount > 0
