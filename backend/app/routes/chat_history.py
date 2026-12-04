from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..graph.checkpoints import delete_thread
from ..services.chat_db import (
    ChatOwnershipError,
    adopt_unowned_chats,
    delete_chat,
    get_all_chats,
    get_chat,
    save_chat,
)
from ..services.deployment import client_id, is_public
from ..services.source_paths import redact_local_paths

router = APIRouter()

# Generous for real chats, small enough that the table can't be used as storage.
MAX_MESSAGES = 400
MAX_MESSAGE_CHARS = 60_000


class ChatSaveRequest(BaseModel):
    chat_id: str = Field(min_length=1, max_length=64)
    messages: list = Field(max_length=MAX_MESSAGES)
    repo_ids: list[str] = Field(max_length=20)
    title: str = Field(default="", max_length=200)


def _scrubbed(chat):
    """Answers saved before paths were made relative hold absolute local paths."""
    chat["messages"] = [
        {**m, "content": redact_local_paths(m.get("content", ""))} if isinstance(m, dict) else m
        for m in chat.get("messages", [])
    ]
    return chat


@router.get("/")
def fetch_all_chats(client: str = Depends(client_id)):
    if not is_public():
        adopt_unowned_chats(client)
    return [_scrubbed(c) for c in get_all_chats(client)]


@router.get("/{chat_id}")
def fetch_chat(chat_id: str, client: str = Depends(client_id)):
    return _scrubbed(get_chat(client, chat_id))


@router.post("/")
def store_chat(req: ChatSaveRequest, client: str = Depends(client_id)):
    if any(len(str(m.get("content", "") if isinstance(m, dict) else m)) > MAX_MESSAGE_CHARS for m in req.messages):
        raise HTTPException(status_code=413, detail="A message is too long to save.")
    try:
        save_chat(client, req.chat_id, req.messages, req.repo_ids, req.title)
    except ChatOwnershipError:
        raise HTTPException(status_code=403, detail="That chat id belongs to another browser.")
    return {"status": "saved"}


@router.delete("/{chat_id}")
def remove_chat(chat_id: str, client: str = Depends(client_id)):
    if delete_chat(client, chat_id):
        # The conversation memory goes too, not just the visible transcript.
        delete_thread(client, chat_id)
    return {"status": "deleted"}
