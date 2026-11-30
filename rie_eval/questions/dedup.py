"""Near-duplicate questions by embedding similarity."""
from __future__ import annotations

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # the model the backend indexes with


def default_embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)
    return lambda texts: model.encode(list(texts), normalize_embeddings=True)


def near_duplicates(questions, embed, threshold=0.9):
    """[(i, j, similarity)] for i < j whose cosine similarity is >= threshold."""
    if len(questions) < 2:
        return []
    import numpy as np

    v = np.asarray(embed(questions), dtype=float)
    v = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)
    sims = v @ v.T
    out = []
    for i in range(len(questions)):
        for j in range(i + 1, len(questions)):
            if sims[i, j] >= threshold:
                out.append((i, j, round(float(sims[i, j]), 3)))
    return out
