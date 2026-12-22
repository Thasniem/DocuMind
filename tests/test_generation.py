from app.generation.llm import generate_answer


def test_generate_answer_contains_citation():
    question = "What embedding model does DocuMind use?"

    context = [
        {
            "source": "retrieval_test.txt",
            "page_number": 1,
            "text": (
                "The all-MiniLM-L6-v2 model generates "
                "384-dimensional embeddings."
            )
        }
    ]

    answer = generate_answer(question, context)

    assert "all-MiniLM-L6-v2" in answer
    assert "[Source: retrieval_test.txt, Page: 1]" in answer


def test_generate_answer_uses_context():
    question = "What database does this project use?"

    context = [
        {
            "source": "sample.txt",
            "page_number": 1,
            "text": "The project uses SQLite for data storage."
        }
    ]

    answer = generate_answer(question, context)

    assert "SQLite" in answer
    assert "[Source: sample.txt, Page: 1]" in answer