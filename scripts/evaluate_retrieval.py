from app.config import VECTORSTORE_DIR
from app.embeddings.embedder import generate_embeddings
from app.vectorstore.indexer import search_index
from app.vectorstore.storage import load_vector_store

TOP_K = 3
SIMILARITY_THRESHOLD = 0.30

TEST_CASES = [
    {
        "question": "Which technology searches document vectors?",
        "expected_source": "retrieval_test.txt"
    },
    {
        "question": "What embedding model does DocuMind use?",
        "expected_source": "retrieval_test.txt"
    },
    {
        "question": "How does DocuMind reduce hallucinations?",
        "expected_source": "sample.txt"
    },
    {
        "question": "What is the capital of Japan?",
        "expected_source": None
    }
]


def evaluate_retrieval():
    index, chunks = load_vector_store(VECTORSTORE_DIR)

    questions = [case["question"] for case in TEST_CASES]
    embeddings = generate_embeddings(questions)

    successful_cases = 0
    reciprocal_ranks = []

    print("\nDOCUMIND RETRIEVAL EVALUATION")
    print("=" * 60)

    for case, embedding in zip(TEST_CASES, embeddings):
        scores, indices = search_index(
            index,
            embedding,
            top_k=TOP_K
        )

        expected = case["expected_source"]

        retrieved = [
            (float(score), chunks[int(idx)])
            for score, idx in zip(scores, indices)
        ]

        if expected is None:
            passed = scores[0] < SIMILARITY_THRESHOLD
            reciprocal_rank = 0.0
        else:
            rank = next(
                (
                    position
                    for position, (_, chunk) in enumerate(retrieved, start=1)
                    if chunk["source"] == expected
                ),
                None
            )

            passed = rank is not None
            reciprocal_rank = 1 / rank if rank else 0.0

        successful_cases += int(passed)
        reciprocal_ranks.append(reciprocal_rank)

        print(f"\nQuestion: {case['question']}")
        print(f"Expected source: {expected or 'No relevant source'}")
        print(f"Top similarity: {scores[0]:.4f}")
        print(f"Result: {'PASS' if passed else 'FAIL'}")

        for score, chunk in retrieved:
            print(
                f"  {score:.4f} | "
                f"{chunk['source']} | "
                f"Chunk {chunk['chunk_id']}"
            )

    total = len(TEST_CASES)
    hit_rate = successful_cases / total
    mrr = sum(reciprocal_ranks) / total

    print("\n" + "=" * 60)
    print(f"Successful cases: {successful_cases}/{total}")
    print(f"Hit rate: {hit_rate:.2%}")
    print(f"MRR: {mrr:.4f}")


if __name__ == "__main__":
    evaluate_retrieval()