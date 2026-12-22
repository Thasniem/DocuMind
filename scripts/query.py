from app.config import VECTORSTORE_DIR
from app.embeddings.embedder import generate_embeddings
from app.vectorstore.indexer import search_index
from app.vectorstore.storage import load_vector_store

SIMILARITY_THRESHOLD = 0.35


def query_documents(question: str, top_k: int = 3):
    index, chunks = load_vector_store(VECTORSTORE_DIR)

    query_embedding = generate_embeddings([question])

    scores, indices = search_index(
        index,
        query_embedding,
        top_k=top_k
    )

    print(f"\nQuestion: {question}")

    relevant_results = [
        (score, idx)
        for score, idx in zip(scores, indices)
        if score >= SIMILARITY_THRESHOLD
    ]

    if not relevant_results:
        print("\nNo sufficiently relevant information found.")
        return

    print("\nRetrieved results:\n")

    for score, idx in relevant_results:
        chunk = chunks[int(idx)]

        print(f"Similarity: {score:.4f}")
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk['page_number']}")
        print(f"Text: {chunk['text']}")
        print("-" * 60)


if __name__ == "__main__":
    question = input("Ask a question about your documents: ").strip()

    if question:
        query_documents(question)
    else:
        print("Please enter a question.")