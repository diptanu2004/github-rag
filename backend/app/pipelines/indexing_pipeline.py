# backend/app/pipelines/indexing_pipeline.py

from ..services.github_service import clone_repo
from ..services.chunking_service import get_all_files, chunk_file
from ..services.embedding_service import embed_query, embed_texts
from ..services.vector_store_service import add_chunks
from ...data.repos.repos_manager import get_repo, mark_indexed

import os

from ..services.deployment import IndexingRejected


def sanitize_metadata(metadata):
    clean = {}

    for key, value in metadata.items():
        if value is None:
            continue

        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            # convert everything else to string
            clean[key] = str(value)

    return clean

def create_repo_embedding(chunks):
    """
    Create a single embedding representing the repo
    """

    # 🔥 prioritize README / docs
    important_chunks = []

    for c in chunks:
        file = c["metadata"].get("filename", "").lower()

        if "readme" in file:
            important_chunks.append(c["content"])

    # fallback → use first few chunks
    if not important_chunks:
        important_chunks = [c["content"] for c in chunks[:10]]

    # 🔹 combine text
    combined_text = "\n\n".join(important_chunks[:5])

    # 🔹 embed
    repo_embedding = embed_query(combined_text)

    return repo_embedding

def run_indexing(repo_url: str, repo_id: str, subdirectory: str = "", limits=None):
    """
    End-to-end indexing pipeline:
    1. Clone repo
    2. Extract files
    3. Chunk files
    4. Generate embeddings
    5. Store in vector DB
    """

    print(f"🔹 Indexing repo: {repo_url}")

    repo_meta = get_repo(repo_id)

    if repo_meta and repo_meta["indexed"]:
        print(f"⚡ Repo '{repo_id}' already indexed. Skipping...")
        return
    

    # Step 1: Clone repo
    repo_path = clone_repo(repo_url, repo_id)

    # Step 2: Get all relevant files
    files = get_all_files(repo_path, subdirectory)

    # Caps for public servers (deployment.index_limits); 0 or missing = no cap.
    limits = limits or {}
    max_file_kb = limits.get("max_file_kb") or 0
    if max_file_kb:
        too_big = [f for f in files if os.path.getsize(f) > max_file_kb * 1024]
        if too_big:
            print(f"⚠️ Skipping {len(too_big)} file(s) over {max_file_kb} KB")
            files = [f for f in files if f not in set(too_big)]

    if not files:
        raise IndexingRejected("No indexable files found (Python, Markdown, notebooks, and similar).")

    max_files = limits.get("max_files") or 0
    if max_files and len(files) > max_files:
        raise IndexingRejected(f"The repository has {len(files)} indexable files; this server indexes up to "
                               f"{max_files}. Try a subfolder.")

    print(f"📄 Found {len(files)} files")

    # Step 3: Chunk all files
    all_chunks = []

    for file_path in files:
        try:
            chunks = chunk_file(file_path)

            # attach repo_id to metadata
            for chunk in chunks:
                chunk["metadata"]["repo_id"] = repo_id
                chunk["metadata"] = sanitize_metadata(chunk["metadata"])

            all_chunks.extend(chunks)

        except Exception as e:
            print(f"⚠️ Skipping file {file_path}: {e}")

    if not all_chunks:
        raise IndexingRejected("No content could be extracted from the repository's files.")

    max_chunks = limits.get("max_chunks") or 0
    if max_chunks and len(all_chunks) > max_chunks:
        raise IndexingRejected(f"The repository splits into {len(all_chunks)} chunks; this server indexes up to "
                               f"{max_chunks}. Try a subfolder.")

    print(f"🧩 Generated {len(all_chunks)} chunks")

    # Step 4: Generate embeddings
    texts = [chunk["content"] for chunk in all_chunks]

    print("🧬 Generating embeddings...")
    embeddings = embed_texts(texts)

    # Step 5: Store in vector DB
    print("💾 Storing in vector DB...")
    add_chunks(
        repo_id=repo_id,
        chunks=all_chunks,
        embeddings=embeddings
    )

    # Mark repo as indexed
    repo_embedding = create_repo_embedding(all_chunks)
    mark_indexed(repo_id, repo_path, repo_embedding)

    print("✅ Indexing completed successfully!")

    return {
        "repo_id": repo_id,
        "files_indexed": len(files),
        "chunks_created": len(all_chunks)
    }