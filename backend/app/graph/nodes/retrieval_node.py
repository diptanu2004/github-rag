from ...services.embedding_service import embed_query
from ...services.retrieval_service import retrieve_chunks
from ...services.source_paths import display_path, redact_local_paths, repo_index
import re
import time


def detect_file_name(query):
    pattern = r'\b[\w\-]+\.(py|js|ts|java|cpp|c|json|md|txt|html|css|ipynb)\b'
    match = re.search(pattern, query.lower())
    return match.group(0) if match else None


def retrieval_node(state):
    start_time = time.perf_counter()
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
                top_k=20,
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
                    top_k=20
                )

        else:
            chunks = retrieve_chunks(
                query_embedding=query_embedding,
                repo_id=repo_id,
                top_k=20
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
            
            # 🔥 TELEMETRY METADATA BUGFIX: Re-assemble source fully because retrieval drops it
            if "source" not in chunk["metadata"] and "filename" in chunk["metadata"]:
                chunk["metadata"]["source"] = chunk["metadata"]["filename"]
                
            all_chunks.append(chunk)
    
    print(f"Sample metadata: {all_chunks[0]['metadata']}" if all_chunks else "No chunks retrieved")
    
    telemetry = state.get("telemetry", {})
    if "timing" not in telemetry:
        telemetry["timing"] = {}
        
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    telemetry["timing"]["retrieval_ms"] = elapsed_ms
    
    # Always mark retrieval performed because we went through this node
    telemetry["retrieval_performed"] = True
    
    # Serialize retrieved documents cleanly for evaluation payload without the gigantic string content
    # Telemetry goes back to the client, so paths are repo-relative.
    repos = repo_index()
    retrieved_docs_telemetry = []
    for rank, c in enumerate(all_chunks, start=1):
        retrieved_docs_telemetry.append({
            "rank": rank,
            "file_path": display_path(c["metadata"], repos),
            "chunk_id": redact_local_paths(c["metadata"].get("chunk_id", "unknown")),
            "score": 1.0 - c.get("distance", 1.0)  # cosine similarity; see retrieval_service
        })
        
    if "retrieval" not in telemetry:
        telemetry["retrieval"] = {}
    telemetry["retrieval"]["documents"] = retrieved_docs_telemetry

    return {
        **state,
        "retrieved_chunks": all_chunks,
        "detected_file": detected_file,
        "telemetry": telemetry
    }