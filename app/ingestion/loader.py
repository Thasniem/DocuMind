
from pathlib import Path
import pymupdf


def load_document(file_path: str) -> list[dict]:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    extension = path.suffix.lower()

    if extension not in {".pdf", ".txt"}:
        raise ValueError(f"Unsupported file format: {extension}")

    pages = []

    if extension == ".pdf":
        with pymupdf.open(path) as document:

            for page_number, page in enumerate(document, start=1):
                text = page.get_text("text")

                if text.strip():
                    pages.append({
                        "page_number": page_number,
                        "text": text
                    })

    else:
        text = path.read_text(encoding="utf-8")

        if text.strip():
            pages.append({
                "page_number": 1,
                "text": text
            })

    if not pages:
        raise ValueError(
            "No extractable text found in the document."
        )

    return pages
