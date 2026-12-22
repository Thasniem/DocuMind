
import pytest
import faiss

from pathlib import Path
from fastapi.testclient import TestClient

from app.api.main import app
import app.api.main as api
import app.api.documents as documents
from scripts.rag import ask_documind


client = TestClient(app)


# 1. API endpoints

def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


# 2. Document listing

def test_list_documents(monkeypatch):
    sample = [{
        "document_id": "abc123",
        "filename": "sample.pdf",
        "file_type": ".pdf",
        "size_bytes": 1024,
        "chunk_count": 5
    }]

    monkeypatch.setattr(api, "list_uploaded_documents", lambda: sample)

    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json()["total_documents"] == 1
    assert response.json()["documents"][0]["filename"] == "sample.pdf"


def test_empty_document_list(monkeypatch):
    monkeypatch.setattr(api, "list_uploaded_documents", lambda: [])

    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json()["total_documents"] == 0


# 3. Document upload

def test_upload_success(monkeypatch, tmp_path):
    async def mock_save(file):
        path = tmp_path / "test.pdf"
        path.write_bytes(b"test")
        return path, "test.pdf"

    def mock_process(path, filename):
        return [{
            "chunk_id": "test_1",
            "source": filename,
            "page_number": 1,
            "text": "Test content"
        }]

    monkeypatch.setattr(api, "save_uploaded_file", mock_save)
    monkeypatch.setattr(api, "process_uploaded_document", mock_process)
    monkeypatch.setattr(api, "rebuild_vector_store", lambda: 1)

    response = client.post(
        "/upload",
        files={"file": ("test.pdf", b"test", "application/pdf")}
    )

    assert response.status_code == 200
    assert response.json()["chunks_created"] == 1
    assert response.json()["total_indexed_chunks"] == 1


def test_upload_failure(monkeypatch):
    async def mock_save(file):
        raise ValueError("Unsupported file format.")

    monkeypatch.setattr(api, "save_uploaded_file", mock_save)

    response = client.post(
        "/upload",
        files={"file": ("test.exe", b"invalid", "application/octet-stream")}
    )

    assert response.status_code == 400


# 4. Document deletion

def test_delete_document(monkeypatch):
    monkeypatch.setattr(
        api,
        "delete_uploaded_document",
        lambda document_id: 10
    )

    response = client.delete("/documents/abc123")

    assert response.status_code == 200
    assert response.json()["remaining_indexed_chunks"] == 10


def test_delete_missing_document(monkeypatch):
    def mock_delete(document_id):
        raise FileNotFoundError("Document not found.")

    monkeypatch.setattr(api, "delete_uploaded_document", mock_delete)

    response = client.delete("/documents/abc123")

    assert response.status_code == 404


def test_delete_invalid_document(monkeypatch):
    def mock_delete(document_id):
        raise ValueError("Invalid document ID.")

    monkeypatch.setattr(api, "delete_uploaded_document", mock_delete)

    response = client.delete("/documents/invalid")

    assert response.status_code == 400


# 5. Question answering API

def test_ask_question(monkeypatch):
    expected = "Python is mentioned. [Source: Resume.pdf, Page: 2]"

    monkeypatch.setattr(api, "ask_documind", lambda question: expected)

    response = client.post(
        "/ask",
        json={"question": "What programming language is mentioned?"}
    )

    assert response.status_code == 200
    assert response.json()["answer"] == expected


def test_empty_question_rejected():
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_question_too_long_rejected():
    response = client.post("/ask", json={"question": "A" * 1001})
    assert response.status_code == 422


def test_generation_error(monkeypatch):
    def mock_ask(question):
        raise RuntimeError("Generation failed.")

    monkeypatch.setattr(api, "ask_documind", mock_ask)

    response = client.post("/ask", json={"question": "Test"})
    assert response.status_code == 500


# 6. Empty vector store

def test_empty_vector_store_rebuild(monkeypatch, tmp_path):
    upload_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    vectorstore_dir = tmp_path / "vectorstore"

    upload_dir.mkdir()
    processed_dir.mkdir()

    monkeypatch.setattr(documents, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(documents, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(documents, "VECTORSTORE_DIR", vectorstore_dir)

    saved = {}

    def mock_save(index, chunks, store_dir):
        saved["vectors"] = index.ntotal
        saved["chunks"] = chunks
        saved["dimension"] = index.d

    monkeypatch.setattr(documents, "save_vector_store", mock_save)

    result = documents.rebuild_vector_store()

    assert result == 0
    assert saved["vectors"] == 0
    assert saved["chunks"] == []
    assert saved["dimension"] == documents.EMBEDDING_DIMENSION


# 7. Actual RAG empty-store behaviour

def test_rag_missing_vector_store(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "scripts.rag.VECTORSTORE_DIR",
        tmp_path / "missing"
    )

    assert ask_documind("What is Python?") == (
        "No documents have been uploaded yet."
    )


def test_rag_rejects_empty_question():
    with pytest.raises(ValueError):
        ask_documind("   ")


# 8. Document ID safety

@pytest.mark.parametrize(
    "document_id",
    ["../sample", "invalid-id", "", "abc123/../../test"]
)
def test_invalid_document_ids(document_id):
    with pytest.raises(ValueError):
        documents.delete_uploaded_document(document_id)
