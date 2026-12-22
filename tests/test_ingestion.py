
import pytest

from app.ingestion.cleaner import clean_text
from app.ingestion.chunker import split_into_chunks
from app.ingestion.loader import load_document


def test_clean_text():
    raw = "  Hello    World \n\n\n Python  "
    result = clean_text(raw)

    assert result == "Hello World\n\n Python"


def test_chunking():
    text = " ".join(["word"] * 1200)

    chunks = split_into_chunks(
        text,
        chunk_size=500,
        overlap=80
    )

    assert len(chunks) == 3
    assert len(chunks[0].split()) == 500
    assert len(chunks[1].split()) == 500
    assert len(chunks[2].split()) == 360


def test_empty_text():
    assert split_into_chunks("") == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        split_into_chunks("Hello world", chunk_size=0)


def test_invalid_file():
    with pytest.raises(FileNotFoundError):
        load_document("nonexistent.pdf")


def test_txt_loader(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("DocuMind is a RAG project.", encoding="utf-8")

    result = load_document(str(file))

    assert len(result) == 1
    assert result[0]["page_number"] == 1
    assert "DocuMind" in result[0]["text"]
