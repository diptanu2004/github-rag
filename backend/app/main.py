from fastapi import FastAPI
from .routes import chat, index_repo, delete_repo, chat_history
from dotenv import load_dotenv
import os
from .services.chat_db import init_db


init_db()

load_dotenv()

app = FastAPI(title="GitHub RAG App")

from fastapi.middleware.cors import CORSMiddleware

# 5173 is Vite's default; the extra ports let the dev server start elsewhere when
# that one is already taken. Override the whole list with FRONTEND_ORIGINS.
FRONTEND_ORIGINS = os.getenv(
    "FRONTEND_ORIGINS",
    "http://localhost:5173,http://localhost:5174,http://localhost:5175",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in FRONTEND_ORIGINS if o.strip()],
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