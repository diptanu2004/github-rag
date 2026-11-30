"""On-disk cache of LLM replies, keyed by everything that shapes the reply.

A run that stops halfway (quota, tunnel down) resumes for free: calls that
already finished come from here. The tunnel URL is not part of the key, since
it changes every Kaggle session while the model stays the same.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path


def cache_key(label, payload) -> str:
    blob = json.dumps({"llm": label, **payload}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ReplyCache:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, llm TEXT, text TEXT, "
                  "finish TEXT, usage TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")

    def _run(self, sql, args=()):
        db = sqlite3.connect(self.path)
        try:
            with db:  # commits
                return db.execute(sql, args).fetchone()
        finally:
            db.close()

    def get(self, key):
        row = self._run("SELECT text, finish, usage FROM replies WHERE key = ?", (key,))
        if row is None:
            return None
        return {"text": row[0], "finish": row[1], "usage": json.loads(row[2] or "{}")}

    def put(self, key, llm, text, finish, usage):
        self._run("INSERT OR REPLACE INTO replies (key, llm, text, finish, usage) VALUES (?, ?, ?, ?, ?)",
                  (key, llm, text, finish, json.dumps(usage)))
