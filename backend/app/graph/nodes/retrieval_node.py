from ...services.embedding_service import embed_query
from ...services.retrieval_service import retrieve_chunks
import re


def detect_file_name(query):
    pattern = r'\b[\w\-]+\.(py|js|ts|java|cpp|c|json|md|txt|html|css|ipynb)\b'
    match = re.search(pattern, query.lower())
    return match.group(0) if match else None


def retrieval_node(state):
    query = state.get("rewritten_query") or state["query"]
    repo_ids = state["selected_repos"]
    query_type = state.get("query_type", "mixed")
    print("Searching repos:", repo_ids)

    query_embedding = embed_query(query)

    detected_file = detect_file_name(query)
    all_chunks = []

    for repo_id in repo_ids:

        print("Detected:", detected_file)

        if detected_file:
            # 🔥 direct filtered query
            chunks = retrieve_chunks(
                query_embedding=query_embedding,
                repo_id=repo_id,
                top_k=10,
                where={"filename": detected_file}
            )

            print("Filtered retrieval for:", detected_file)
            print("Returned:", [c["metadata"]["filename"] for c in chunks])

            # fallback if empty
            if not chunks:
                print("⚠️ fallback to semantic search")
                chunks = retrieve_chunks(
                    query_embedding=query_embedding,
                    repo_id=repo_id,
                    top_k=5
                )

        else:
            chunks = retrieve_chunks(
                query_embedding=query_embedding,
                repo_id=repo_id,
                top_k=5
            )

        # post-processing
        filtered_chunks = []

        for chunk in chunks:

            chunk['metadata']['repo_id'] = repo_id

            if query_type == "mixed":
                filtered_chunks.append(chunk)
            else:
                if chunk["metadata"].get("type") == query_type:
                    filtered_chunks.append(chunk)

        # 🔥 fallback if empty
        if not filtered_chunks:
            filtered_chunks = chunks

        for chunk in filtered_chunks:
            chunk["metadata"]["repo_id"] = repo_id
            all_chunks.append(chunk)
    
    print("Sample metadata:", all_chunks[0]["metadata"])
    for c in all_chunks:
        if 'ipynb' in c['metadata']['filename']:
            print(c['metadata']['filename'])

    return {
        **state,
        "retrieved_chunks": all_chunks,
        "detected_file": detected_file
    }