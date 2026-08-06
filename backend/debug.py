from backend.app.graph.graph_builder import build_graph
import traceback

def test():
    try:
        graph = build_graph()
        config = {"configurable": {"thread_id": "debug-xyz-125"}}
        state = {
            "query": "What is repository indexing?",
            "repo_ids": [],
            "selected_repos": [],
            "retrieved_chunks": [],
            "query_type": "mixed",
            "chat_history": [],
            "answer": "",
            "detected_file": "",
            "repo_scores": {},
            "route_action": "",
            "rewritten_query": ""
        }
        print("Invoking graph 1...")
        res = graph.invoke(state, config=config)
        
        print("Invoking graph 2...")
        state2 = {"query": "Can you summarize that?"}
        res2 = graph.invoke(state2, config=config)
        
        print("Invoking graph 3...")
        state3 = {"query": "What about embeddings?"}
        res3 = graph.invoke(state3, config=config)
        
        print("Success!")
    except Exception as e:
        traceback.print_exc()

if __name__ == "__main__":
    test()
