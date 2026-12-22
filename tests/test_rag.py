
import numpy as np
import pytest

from scripts import rag


def test_ask_documind_when_vector_store_is_missing(monkeypatch):
    def mock_load_vector_store(store_dir):
        raise FileNotFoundError("Vector store not found.")

    monkeypatch.setattr(
        rag,
        "load_vector_store",
        mock_load_vector_store
    )

    answer = rag.ask_documind("What is DocuMind?")

    assert answer == "No documents have been uploaded yet."


def test_ask_documind_when_vector_store_is_empty(monkeypatch):
    class MockIndex:
        ntotal = 0

    monkeypatch.setattr(
        rag,
        "load_vector_store",
        lambda store_dir: (MockIndex(), [])
    )

    answer = rag.ask_documind("What is DocuMind?")

    assert answer == "No documents have been uploaded yet."


def test_ask_documind_with_relevant_document(monkeypatch):
    class MockIndex:
        ntotal = 1

    chunks = [
        {
            "source": "sample.txt",
            "page_number": 1,
            "text": "DocuMind uses FAISS for vector similarity search."
        }
    ]

    monkeypatch.setattr(
        rag,
        "load_vector_store",
        lambda store_dir: (MockIndex(), chunks)
    )

    monkeypatch.setattr(
        rag,
        "generate_embeddings",
        lambda texts: np.array([[0.1, 0.2]], dtype=np.float32)
    )

    monkeypatch.setattr(
        rag,
        "search_index",
        lambda index, query_embedding, top_k: (
            np.array([0.85]),
            np.array([0])
        )
    )

    monkeypatch.setattr(
        rag,
        "generate_answer",
        lambda question, context: (
            "DocuMind uses FAISS. "
            "[Source: sample.txt, Page: 1]"
        )
    )

    answer = rag.ask_documind("What does DocuMind use for vector search?")

    assert "FAISS" in answer
    assert "[Source: sample.txt, Page: 1]" in answer


def test_ask_documind_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag.ask_documind("")
