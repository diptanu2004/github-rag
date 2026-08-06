from backend.app.routes.chat import chat, ChatRequest
from fastapi import Request
import traceback

def test():
    try:
        req = ChatRequest(query="What is repository indexing?", chat_id="test-crash")
        res = chat(req)
        print("Success!", res)
    except Exception as e:
        traceback.print_exc()

if __name__ == "__main__":
    test()
