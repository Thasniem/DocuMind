
import faiss
import numpy as np


def create_index(embeddings: np.ndarray) -> faiss.Index:
    """Create a FAISS index from normalized embedding vectors."""

    if not isinstance(embeddings, np.ndarray):
        raise TypeError("Embeddings must be a NumPy array.")

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D array.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numerical values.")

    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    return index


def search_index(
    index: faiss.Index,
    query_embedding: np.ndarray,
    top_k: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Find the most similar vectors in the FAISS index."""

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if index.ntotal == 0:
        raise ValueError("Cannot search an empty index.")

    query = np.asarray(query_embedding, dtype=np.float32)

    if query.ndim == 1:
        query = query.reshape(1, -1)

    if query.ndim != 2 or query.shape[0] != 1:
        raise ValueError("Query must contain exactly one embedding.")

    if query.shape[1] != index.d:
        raise ValueError("Query embedding dimension does not match index.")

    if not np.isfinite(query).all():
        raise ValueError("Query contains invalid numerical values.")

    query = np.ascontiguousarray(query)

    scores, indices = index.search(
        query,
        min(top_k, index.ntotal)
    )

    return scores[0], indices[0]
