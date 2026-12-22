import json

from app.config import PROCESSED_DIR, VECTORSTORE_DIR
from app.embeddings.embedder import generate_embeddings
from app.vectorstore.indexer import create_index
from app.vectorstore.storage import save_vector_store


def build_index():
    processed_files = sorted(PROCESSED_DIR.glob("*.json"))

    if not processed_files:
        raise FileNotFoundError("No processed documents found.")

    all_chunks = []

    for file_path in processed_files:
        with file_path.open("r", encoding="utf-8") as file:
            document = json.load(file)

        all_chunks.extend(document["chunks"])

    if not all_chunks:
        raise ValueError("No document chunks available.")

    texts = [chunk["text"] for chunk in all_chunks]

    embeddings = generate_embeddings(texts)
    index = create_index(embeddings)

    save_vector_store(index, all_chunks, VECTORSTORE_DIR)

    print("Index built successfully!")
    print(f"Documents processed: {len(processed_files)}")
    print(f"Total chunks indexed: {len(all_chunks)}")
    print(f"Vector dimensions: {index.d}")
    print(f"Saved to: {VECTORSTORE_DIR}")


if __name__ == "__main__":
    build_index()