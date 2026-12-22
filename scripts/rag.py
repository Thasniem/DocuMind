
from app.config import VECTORSTORE_DIR
from app.embeddings.embedder import generate_embeddings
from app.vectorstore.indexer import search_index
from app.vectorstore.storage import load_vector_store
from app.generation.llm import generate_answer

SIMILARITY_THRESHOLD = 0.30


def ask_documind(question: str, top_k: int = 3) -> str:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    try:
        index, chunks = load_vector_store(VECTORSTORE_DIR)
    except FileNotFoundError:
        return "No documents have been uploaded yet."

    if index.ntotal == 0 or not chunks:
        return "No documents have been uploaded yet."

    query_embedding = generate_embeddings([question])

    scores, indices = search_index(
        index,
        query_embedding,
        top_k=top_k
    )

    relevant_chunks = [
        chunks[int(idx)]
        for score, idx in zip(scores, indices)
        if int(idx) >= 0 and score >= SIMILARITY_THRESHOLD
    ]

    if not relevant_chunks:
        return "No sufficiently relevant information found."

    answer = generate_answer(question, relevant_chunks)

    return answer


if __name__ == "__main__":
    question = input("Ask DocuMind: ").strip()

    if question:
        answer = ask_documind(question)
        print("\nDocuMind Answer:\n")
        print(answer)
    else:
        print("Please enter a question.")
