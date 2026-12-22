
import json
import hashlib
import re
from pathlib import Path

import faiss
from fastapi import UploadFile

from app.config import UPLOAD_DIR, PROCESSED_DIR, VECTORSTORE_DIR
from app.ingestion.loader import load_document
from app.ingestion.cleaner import clean_text
from app.ingestion.chunker import split_into_chunks
from app.embeddings.embedder import (
    generate_embeddings,
    EMBEDDING_DIMENSION
)
from app.vectorstore.indexer import create_index
from app.vectorstore.storage import save_vector_store


MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB

DOCUMENT_ID_PATTERN = re.compile(
    r"^(?:[0-9a-f]{32}|[0-9a-f]{64})$",
    re.IGNORECASE
)


async def save_uploaded_file(file: UploadFile) -> tuple[Path, str]:
    if not file.filename:
        raise ValueError("Filename is required.")

    original_filename = Path(
        file.filename.replace("\\", "/")
    ).name

    extension = Path(original_filename).suffix.lower()

    if extension not in {".pdf", ".txt"}:
        raise ValueError("Only PDF and TXT files are supported.")

    content = await file.read(MAX_UPLOAD_SIZE + 1)

    if not content:
        raise ValueError("Uploaded file is empty.")

    if len(content) > MAX_UPLOAD_SIZE:
        raise ValueError("File size exceeds the 10 MB limit.")

    file_hash = hashlib.sha256(content).hexdigest()

    # Prevent duplicate uploads based on file content.
    for existing_file in UPLOAD_DIR.iterdir():
        if existing_file.is_file():
            existing_hash = hashlib.sha256(
                existing_file.read_bytes()
            ).hexdigest()

            if existing_hash == file_hash:
                raise ValueError(
                    "This document has already been uploaded."
                )

    unique_name = f"{file_hash}{extension}"
    file_path = UPLOAD_DIR / unique_name
    file_path.write_bytes(content)

    return file_path, original_filename


def process_uploaded_document(
    file_path: Path,
    original_filename: str
) -> list[dict]:

    pages = load_document(str(file_path))
    document_chunks = []

    for page in pages:
        cleaned_text = clean_text(page["text"])
        chunks = split_into_chunks(cleaned_text)

        for chunk_number, chunk_text in enumerate(chunks, start=1):
            document_chunks.append({
                "chunk_id": (
                    f"{file_path.stem}_"
                    f"{page['page_number']}_"
                    f"{chunk_number}"
                ),
                "source": original_filename,
                "page_number": page["page_number"],
                "text": chunk_text
            })

    if not document_chunks:
        raise ValueError(
            "No usable text found in the uploaded document."
        )

    processed_path = PROCESSED_DIR / f"{file_path.stem}.json"

    processed_path.write_text(
        json.dumps(
            document_chunks,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return document_chunks


def rebuild_vector_store() -> int:
    all_chunks = []

    # Include only hash-named uploaded documents.
    for uploaded_file in UPLOAD_DIR.iterdir():

        if not uploaded_file.is_file():
            continue

        document_id = uploaded_file.stem

        if not DOCUMENT_ID_PATTERN.fullmatch(document_id):
            continue

        processed_path = PROCESSED_DIR / f"{document_id}.json"

        if not processed_path.exists():
            raise FileNotFoundError(
                f"Processed document missing for: {uploaded_file.name}"
            )

        data = json.loads(
            processed_path.read_text(encoding="utf-8")
        )

        if isinstance(data, list):
            document_chunks = data
        elif isinstance(data, dict):
            document_chunks = data.get("chunks", [])
        else:
            raise ValueError(
                f"Invalid processed document format: {processed_path.name}"
            )

        if not isinstance(document_chunks, list) or not document_chunks:
            raise ValueError(
                f"No valid chunks found in: {processed_path.name}"
            )

        if not all(
            isinstance(chunk, dict)
            and isinstance(chunk.get("text"), str)
            and chunk["text"].strip()
            for chunk in document_chunks
        ):
            raise ValueError(
                f"Invalid chunk metadata in: {processed_path.name}"
            )

        all_chunks.extend(document_chunks)

    # Create a valid empty index if no documents remain.
    if not all_chunks:
        index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)

        save_vector_store(
            index,
            [],
            VECTORSTORE_DIR
        )

        return 0

    texts = [chunk["text"] for chunk in all_chunks]

    embeddings = generate_embeddings(texts)
    index = create_index(embeddings)

    save_vector_store(
        index,
        all_chunks,
        VECTORSTORE_DIR
    )

    return len(all_chunks)


def list_uploaded_documents() -> list[dict]:
    documents = []

    for uploaded_file in UPLOAD_DIR.iterdir():

        if not uploaded_file.is_file():
            continue

        document_id = uploaded_file.stem

        if not DOCUMENT_ID_PATTERN.fullmatch(document_id):
            continue

        processed_path = PROCESSED_DIR / f"{document_id}.json"

        if not processed_path.exists():
            continue

        try:
            data = json.loads(
                processed_path.read_text(encoding="utf-8")
            )

            if isinstance(data, list):
                chunks = data
            elif isinstance(data, dict):
                chunks = data.get("chunks", [])
            else:
                continue

            if not isinstance(chunks, list):
                continue

            original_filename = uploaded_file.name

            if chunks and isinstance(chunks[0], dict):
                original_filename = chunks[0].get(
                    "source",
                    uploaded_file.name
                )

            documents.append({
                "document_id": document_id,
                "filename": original_filename,
                "file_type": uploaded_file.suffix.lower(),
                "size_bytes": uploaded_file.stat().st_size,
                "chunk_count": len(chunks)
            })

        except (json.JSONDecodeError, OSError):
            continue

    return documents


def delete_uploaded_document(document_id: str) -> int:
    # Validate the ID before constructing file paths.
    if not DOCUMENT_ID_PATTERN.fullmatch(document_id):
        raise ValueError("Invalid document ID.")

    uploaded_file = UPLOAD_DIR / f"{document_id}.pdf"

    if not uploaded_file.exists():
        uploaded_file = UPLOAD_DIR / f"{document_id}.txt"

    processed_file = PROCESSED_DIR / f"{document_id}.json"

    if not uploaded_file.exists():
        raise FileNotFoundError("Uploaded document not found.")

    if not processed_file.exists():
        raise FileNotFoundError("Processed document not found.")

    # Remove the uploaded file and its processed chunks.
    uploaded_file.unlink()
    processed_file.unlink()

    # Rebuild the index without the deleted document.
    return rebuild_vector_store()
