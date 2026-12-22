
import json
import os
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_URL = f"{OLLAMA_BASE_URL}/api/chat"
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")

ABSTENTION = (
    "The uploaded documents do not contain enough information "
    "to answer this question."
)


def generate_answer(question: str, context_chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"Source: {chunk['source']}, Page: {chunk['page_number']}\n"
        f"Text: {chunk['text']}"
        for chunk in context_chunks
    )

    system_prompt = (
        "You are a document question-answering assistant. "
        "Answer questions using only the provided context. "
        "When the answer is present, state it directly and cite "
        "the source using [Source: filename, Page: number]. "
        f"If the answer is absent, reply exactly: {ABSTENTION}"
    )

    user_prompt = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 150
        }
    }

    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        return result["message"]["content"].strip()

    except HTTPError as error:
        raise RuntimeError(
            f"Ollama returned HTTP error {error.code}."
        ) from error

    except URLError as error:
        raise RuntimeError(
            "Could not connect to Ollama. Make sure Ollama is running."
        ) from error
