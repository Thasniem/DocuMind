
import json
from pathlib import Path

import faiss


def save_vector_store(index, chunks, store_dir):
    """Save the FAISS index and corresponding chunk metadata."""

    directory = Path(store_dir)
    directory.mkdir(parents=True, exist_ok=True)

    index_path = directory / "documents.faiss"
    metadata_path = directory / "chunks.json"

    if index.ntotal != len(chunks):
        raise ValueError("Index and metadata counts do not match.")

    faiss.write_index(index, str(index_path))

    metadata_path.write_text(
        json.dumps(chunks, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )


def load_vector_store(store_dir):
    """Load a previously saved FAISS index and its metadata."""

    directory = Path(store_dir)

    index_path = directory / "documents.faiss"
    metadata_path = directory / "chunks.json"

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Saved vector store not found.")

    index = faiss.read_index(str(index_path))

    chunks = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    if index.ntotal != len(chunks):
        raise ValueError("Index and metadata counts do not match.")

    return index, chunks
