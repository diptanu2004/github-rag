import chromadb
import os

BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DATA_DIR = os.path.join(BASE_PATH, "data")
VECTOR_DB_DIR = os.path.join(DATA_DIR, "vector_store")

client = chromadb.PersistentClient(path=VECTOR_DB_DIR)


def get_collection(repo_id: str):
    # The metric only applies when a collection is first created. Collections
    # made before this setting stay on squared L2 until the repo is reindexed;
    # retrieval_service converts their distances so scores are comparable.
    return client.get_or_create_collection(name=repo_id, metadata={"hnsw:space": "cosine"})


def collection_space(collection):
    """The distance metric a collection was created with: "cosine", "l2" or "ip"."""
    config = collection.configuration_json or {}
    return config.get("hnsw", {}).get("space") or (collection.metadata or {}).get("hnsw:space", "l2")

def add_chunks(repo_id, chunks, embeddings, batch_size=500):
    collection = get_collection(repo_id)

    print("Repo ID:", repo_id)
    print("Storing chunks in folder:", VECTOR_DB_DIR)

    ids = [chunk["metadata"]["chunk_id"] for chunk in chunks]
    documents = [chunk["content"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]

    total = len(ids)

    for i in range(0, total, batch_size):
        batch_ids = ids[i:i + batch_size]
        batch_docs = documents[i:i + batch_size]
        batch_meta = metadatas[i:i + batch_size]
        batch_emb = embeddings[i:i + batch_size]

        collection.upsert(   # 🔥 use upsert instead of add
            ids=batch_ids,
            documents=batch_docs,
            embeddings=batch_emb,
            metadatas=batch_meta
        )

        print(f"✅ Stored batch {i} → {i + len(batch_ids)} / {total}")
    
    print("📊 Final count:", collection.count())

def query_vector_store(repo_id, query_embedding, top_k=5, where=None):
    collection = get_collection(repo_id)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where = where
    )

    return results

def delete_collection(repo_id):
    try:
        client.delete_collection(name=repo_id)
        print(f"🗑️ Deleted vector collection: {repo_id}")
    except Exception as e:
        print(f"⚠️ Could not delete collection: {e}")