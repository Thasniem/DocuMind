
import json
import numpy as np

from app.embeddings.embedder import generate_embeddings
from app.vectorstore.indexer import create_index, search_index
from app.config import PROCESSED_DIR


# Load previously ingested document
document_path = PROCESSED_DIR / "retrieval_test.json"

with document_path.open("r", encoding="utf-8") as file:
    document = json.load(file)

chunks = document["chunks"]
texts = [chunk["text"] for chunk in chunks]

if not texts:
    raise ValueError("No chunks found in the document.")

# Generate document embeddings
document_embeddings = generate_embeddings(texts)

# Build FAISS index
index = create_index(document_embeddings)

# Search using a natural-language question
question = "Which technology searches for similar document vectors?"

query_embedding = generate_embeddings([question])

scores, indices = search_index(
    index,
    query_embedding,
    top_k=5
)

# Display retrieved chunks with their metadata
print("\nUser question:", question)
print("\nRetrieved results:\n")

for score, idx in zip(scores, indices):
    chunk = chunks[int(idx)]

    print(f"Similarity: {score:.4f}")
    print(f"Source: {chunk['source']}")
    print(f"Page: {chunk['page_number']}")
    print(f"Text: {chunk['text']}")
    print("-" * 60)

print("\nRetrieval test completed!")
