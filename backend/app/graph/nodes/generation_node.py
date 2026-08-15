from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()

if os.getenv("LLM_PROVIDER") == "groq":
    llm = ChatGroq(model='llama-3.3-70b-versatile', api_key=os.getenv("GROQ_API_KEY"))
else:
    llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', api_key=os.getenv("GOOGLE_API_KEY"))


def generation_node(state):
    print("\n--- ENTERING generation_node ---")
    query = state["query"]
    docs = state["retrieved_chunks"]
    history = state.get("chat_history", [])

    # 🔥 format retrieved context
    formatted_docs = "\n\n".join([
        f"[Repo: {d['metadata'].get('repo_id', 'unknown')}] "
        f"[File: {d['metadata'].get('source', '')}] "
        f"(Lines {d['metadata'].get('start_line', '?')}-{d['metadata'].get('end_line', '?')})\n"
        f"{d['content']}"
        for d in docs[:6]   # limit context 🔥
    ])

    # 🔥 format chat history
    history_text = "\n".join([
        f"{m['role']}: {m['content']}" for m in history[-5:]
    ])

    prompt = PromptTemplate(
        input_variables=["query", "docs", "history"],
        template="""
You are a senior software engineer assistant.

Use the provided context to answer the question accurately.

If the answer is not in the context, say you don't know.

If you can provide code examples, do so.

Also include code snippets from the retrieved context if relevant, and cite the source file and repo.

FORMAT YOUR RESPONSE IN CLEAN MARKDOWN:
- Use headings (##, ###)
- Use bullet points where needed
- Use code blocks (```python) for code
- Keep it structured and readable

If the answer involves code explanation:
- First explain briefly
- Then show code snippets if relevant

When including code:
- Always use proper markdown code blocks
- Use ```python or appropriate language
- Keep code separate from explanation

Chat History:
{history}

Context:
{docs}

Question:
{query}

Answer:
"""
    )

    final_prompt = prompt.invoke({
        "query": query,
        "docs": formatted_docs,
        "history": history_text
    })

    print("Calling LLM in generation_node...")
    response = llm.invoke(final_prompt.to_string())
    print("LLM generation finished!")

    updated_history = history + [
        {"role": "user", "content": query},
        {"role": "assistant", "content": response.content}
    ]

    return {
        **state,
        "answer": response.content,
        "chat_history": updated_history
    }