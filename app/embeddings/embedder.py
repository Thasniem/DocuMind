
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


@lru_cache(maxsize=1)
def get_model():
    """Load and cache the embedding model on CPU."""
    return SentenceTransformer(MODEL_NAME, device="cpu")


def generate_embeddings(texts: list[str]) -> np.ndarray:
    """Convert text chunks into normalized numerical vectors."""

    if not isinstance(texts, list):
        raise TypeError("Input must be a list of strings.")

    if not texts:
        return np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype=np.float32
        )

    if not all(isinstance(text, str) for text in texts):
        raise TypeError("Every item must be a string.")

    if not all(text.strip() for text in texts):
        raise ValueError("Text chunks cannot be empty.")

    model = get_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings.astype(np.float32)
