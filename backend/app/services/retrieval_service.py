from .vector_store_service import get_collection, collection_space


def retrieve_chunks(query_embedding, repo_id, top_k=5, where=None):
    collection = get_collection(repo_id)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where  # 🔥 THIS IS CRITICAL
    )

    # Every chunk carries a *cosine* distance (0 = identical, 1 = orthogonal), so
    # 1 - distance is cosine similarity and chunks from different repos rank on
    # one scale. Older collections were created with squared L2; embeddings are
    # normalised, so there L2² = 2 - 2·cos and cosine distance = L2² / 2.
    scale = 0.5 if collection_space(collection) == "l2" else 1.0

    distances = results.get("distances")
    chunks = []

    for i in range(len(results["documents"][0])):
        dist = distances[0][i] * scale if distances else 0.0
        chunks.append({
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": dist
        })

    return chunks
