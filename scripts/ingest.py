
import json
import argparse
from pathlib import Path

from app.config import PROCESSED_DIR
from app.ingestion.loader import load_document
from app.ingestion.cleaner import clean_text
from app.ingestion.chunker import split_into_chunks


def ingest_document(file_path: str) -> dict:

    path = Path(file_path)

    pages = load_document(str(path))

    all_chunks = []
    chunk_id = 0

    for page in pages:

        cleaned_text = clean_text(page["text"])

        chunks = split_into_chunks(cleaned_text)

        for chunk in chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "source": path.name,
                "page_number": page["page_number"],
                "text": chunk
            })

            chunk_id += 1

    result = {
        "document_name": path.name,
        "total_pages": len(pages),
        "total_chunks": len(all_chunks),
        "chunks": all_chunks
    }

    output_path = PROCESSED_DIR / f"{path.stem}.json"

    output_path.write_text(
        json.dumps(result, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    return result


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="DocuMind document ingestion pipeline"
    )

    parser.add_argument(
        "file",
        help="Path to a PDF or TXT document"
    )

    args = parser.parse_args()

    result = ingest_document(args.file)

    print("\nDocument ingestion completed!")
    print(f"Document: {result['document_name']}")
    print(f"Pages: {result['total_pages']}")
    print(f"Chunks: {result['total_chunks']}")
    print(f"Output: {PROCESSED_DIR}")
