from fastapi import FastAPI
from .routes import chat, index_repo, delete_repo, chat_history
from dotenv import load_dotenv
import os
from .services.chat_db import init_db


init_db()

load_dotenv()

app = FastAPI(title="GitHub RAG App")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(index_repo.router, prefix="/repos", tags=["Repos"])
app.include_router(chat.router, prefix="/chat", tags=["Chat"])
app.include_router(delete_repo.router, prefix="/delete", tags=["Delete"])
app.include_router(chat_history.router, prefix="/chats", tags=["Chat History"])

@app.get('/')
def root():
    return {"message": "Welcome to the GitHub RAG App! Use /docs for API documentation."}