# from .vector_store_service import query_vector_store

# def retrieve_chunks(query_embedding, repo_id, top_k=5, where=None):
#     results = query_vector_store(repo_id, query_embedding, top_k, where=where)
    
#     chunks = []
#     for i in range(len(results['documents'][0])):
#         chunks.append({
#             'content': results['documents'][0][i],
#             'metadata': results['metadatas'][0][i]
#         })
        
#     return chunks
from .vector_store_service import get_collection
def retrieve_chunks(query_embedding, repo_id, top_k=5, where=None):
    collection = get_collection(repo_id)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where  # 🔥 THIS IS CRITICAL
    )

    chunks = []

    for i in range(len(results["documents"][0])):
        chunks.append({
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i]
        })

    return chunks