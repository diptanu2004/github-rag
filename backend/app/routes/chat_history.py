from fastapi import APIRouter
from pydantic import BaseModel
from ..services.chat_db import save_chat, get_all_chats, get_chat, delete_chat

router = APIRouter()

class ChatSaveRequest(BaseModel):
    chat_id: str
    messages: list
    repo_ids: list
    title: str = ""

@router.get("/")
def fetch_all_chats():
    return get_all_chats()

@router.get("/{chat_id}")
def fetch_chat(chat_id: str):
    return get_chat(chat_id)

@router.post("/")
def store_chat(req: ChatSaveRequest):
    save_chat(req.chat_id, req.messages, req.repo_ids, req.title)
    return {"status": "saved"}

@router.delete("/{chat_id}")
def remove_chat(chat_id: str):
    delete_chat(chat_id)
    return {"status": "deleted"}