
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field

from scripts.rag import ask_documind
from app.api.documents import (
    save_uploaded_file,
    process_uploaded_document,
    rebuild_vector_store,
    list_uploaded_documents,
    delete_uploaded_document
)

app = FastAPI(
    title="DocuMind API",
    description="Document-grounded RAG knowledge assistant",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=1000,
        description="Question about uploaded documents"
    )


class AnswerResponse(BaseModel):
    question: str
    answer: str


@app.get("/")
def home():
    return {
        "message": "Welcome to DocuMind API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    try:
        answer = ask_documind(request.question)

        return AnswerResponse(
            question=request.question,
            answer=answer
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    file_path = None

    try:
        file_path, original_filename = await save_uploaded_file(file)

        chunks = process_uploaded_document(
            file_path,
            original_filename
        )

        total_chunks = rebuild_vector_store()

        return {
            "message": "Document uploaded and indexed successfully.",
            "filename": original_filename,
            "chunks_created": len(chunks),
            "total_indexed_chunks": total_chunks
        }

    except (ValueError, FileNotFoundError) as error:
        if file_path and file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        if file_path and file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:
        await file.close()


@app.get("/documents")
def get_documents():
    try:
        documents = list_uploaded_documents()

        return {
            "total_documents": len(documents),
            "documents": documents
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.delete("/documents/{document_id}")
def remove_document(document_id: str):
    try:
        remaining_chunks = delete_uploaded_document(document_id)

        return {
            "message": "Document deleted successfully.",
            "document_id": document_id,
            "remaining_indexed_chunks": remaining_chunks
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
