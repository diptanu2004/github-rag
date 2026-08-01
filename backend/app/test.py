# backend/test_full_pipeline.py

from .pipelines.indexing_pipeline import run_indexing
from ..data.repos.repos_manager import add_repo, get_repo, load_registry
from .graph.graph_builder import build_graph
from .graph.state import GraphState

# 🔹 Configure repos here
REPOS = [
    {
        "url": "https://github.com/pallets/flask",
        "subdir": "examples/tutorial"
    },
    {
        "url": "https://github.com/diptanu2004/Langchain_tuts.git",
        "subdir": ""
    }
]

FORCE_REINDEX = False


def index_repos():
    print("🚀 Indexing phase...\n")

    for repo in REPOS:
        repo_url = repo["url"]
        subdir = repo["subdir"]

        print("=" * 60)
        print(f"📦 Repo: {repo_url}")
        print(f"📂 Subdir: {subdir if subdir else 'None'}")

        # 🔹 register repo
        repo_id = add_repo(repo_url, subdir)
        print(f"🆔 Repo ID: {repo_id}")

        repo_meta = get_repo(repo_id)

        # 🔹 skip if already indexed
        if repo_meta and repo_meta.get("indexed") and not FORCE_REINDEX:
            print("⚡ Already indexed. Skipping...\n")
            continue

        try:
            run_indexing(repo_url, repo_id)
            print("✅ Indexed successfully\n")
        except Exception as e:
            print(f"❌ Indexing failed: {e}\n")


def get_indexed_repo_ids():
    data = load_registry()
    return [r["repo_id"] for r in data["repos"] if r.get("indexed")]


def chat_loop():
    print("\n💬 Starting chat...\n(Type 'exit' to quit)\n")

    graph = build_graph()

    repo_ids = get_indexed_repo_ids()

    if not repo_ids:
        print("❌ No indexed repos found. Exiting.")
        return

    print(f"📚 Available repos: {repo_ids}")

    chat_history = []

    while True:
        query = input("\n👤 You: ")

        if query.lower() == "exit":
            break

        state: GraphState = {
            "query": query,
            "repo_ids": repo_ids,
            "selected_repos": repo_ids,
            "retrieved_chunks": [],
            "query_type": "mixed",
            "chat_history": chat_history,
            "answer": "",
            "detected_file": "",
            "repo_scores": {}
        }

        print("\n🔍 Running pipeline...\n")

        workflow = graph

        result = workflow.invoke(state, config={"configurable":{
            "thread_id": "test_thread"
        }})

        answer = result.get("answer", "")

        print("🤖 Assistant:\n")
        print(answer)
        print("\n" + "=" * 60)

        # 🔹 update chat history
        chat_history.append({"role": "user", "content": query})
        chat_history.append({"role": "assistant", "content": answer})


def main():
    print("🔥 FULL PIPELINE TEST\n")

    index_repos()
    chat_loop()


if __name__ == "__main__":
    main()