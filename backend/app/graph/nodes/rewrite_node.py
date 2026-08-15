from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv

load_dotenv()

if os.getenv("LLM_PROVIDER") == "groq":
    llm = ChatGroq(model='llama-3.3-70b-versatile', api_key=os.getenv("GROQ_API_KEY"))
else:
    llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', api_key=os.getenv("GOOGLE_API_KEY"))

class RewriteDecision(BaseModel):
    rewritten_query: str = Field(description="The standalone rewritten query.")

def rewrite_node(state):
    query = state["query"]
    history = state.get("chat_history", [])
    
    history_text = "\n".join([f"{m['role']}: {m['content']}" for m in history[-5:]])
    
    prompt = f"""You are a query rewriting agent. Your ONLY job is to take a follow-up user query and rewrite it into a standalone query that can be used for vector retrieval.
    Do not answer the query. Just provide the rewritten string.
    
    Example:
    History:
    user: How does indexing work?
    assistant: Indexing works by loading the repository and splitting it.
    
    Latest Query: What happens after that?
    Rewritten: What happens after loading and splitting the repository in indexing?
    
    Chat History:
    {history_text}
    
    Latest Query:
    {query}
    """
    
    structured_llm = llm.with_structured_output(RewriteDecision)
    result = structured_llm.invoke(prompt)
    
    print(f"REWRITTEN QUERY: {result.rewritten_query}")
    
    return {
        **state,
        "rewritten_query": result.rewritten_query
    }
