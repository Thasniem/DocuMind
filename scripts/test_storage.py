
import json

from app.config import PROCESSED_DIR, VECTORSTORE_DIR
from app.embeddings.embedder import generate_embeddings
from app.vectorstore.indexer import create_index, search_index
from app.vectorstore.storage import save_vector_store, load_vector_store


# Load processed document chunks
document_path = PROCESSED_DIR / "retrieval_test.json"

with document_path.open("r", encoding="utf-8") as file:
    document = json.load(file)

chunks = document["chunks"]
texts = [chunk["text"] for chunk in chunks]

# Generate embeddings and build the index
embeddings = generate_embeddings(texts)
index = create_index(embeddings)

# Save index and metadata
save_vector_store(index, chunks, VECTORSTORE_DIR)

print("Vector store saved successfully.")

# Load the saved index and metadata
loaded_index, loaded_chunks = load_vector_store(VECTORSTORE_DIR)

print("Vector store loaded successfully.")
print("Vectors:", loaded_index.ntotal)
print("Metadata records:", len(loaded_chunks))

# Search using the restored index
question = "Which technology searches for similar document vectors?"
query_embedding = generate_embeddings([question])

scores, indices = search_index(
    loaded_index,
    query_embedding,
    top_k=5
)

print("\nRetrieved results after reloading:\n")

for score, idx in zip(scores, indices):
    chunk = loaded_chunks[int(idx)]

    print(f"Similarity: {score:.4f}")
    print(f"Source: {chunk['source']}")
    print(f"Page: {chunk['page_number']}")
    print(f"Text: {chunk['text']}")
    print("-" * 60)

assert loaded_index.ntotal == len(loaded_chunks)
assert loaded_chunks == chunks

print("\nPersistence test passed!")
