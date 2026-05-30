import logging
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
from pydantic import BaseModel, Field

from app.services.ingestion import IngestionError, ingest_pdf
from app.services.rag_pipeline import RagPipelineError, RagResponse, answer_question
from app.services.vector_store import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Chatbot API")
store = VectorStore()


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)


class UploadResponse(BaseModel):
    filename: str
    text_length: int


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")
    if file.content_type not in (None, "", "application/pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    content = await file.read()
    try:
        result = ingest_pdf(content, file.filename, store=store)
        logger.info(
            "upload.ok filename=%s text_length=%s",
            result.get("filename"),
            result.get("text_length"),
        )
        return UploadResponse(**result)
    except IngestionError as exc:
        logger.warning("upload.invalid filename=%s error=%s", file.filename, str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("upload.failed filename=%s", file.filename)
        raise HTTPException(status_code=500, detail="Upload failed")


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest) -> QueryResponse:
    try:
        result: RagResponse = answer_question(payload.question, store=store)
        logger.info(
            "query.ok question_len=%d answer_len=%d sources=%d",
            len(payload.question),
            len(result.get("answer", "")),
            len(result.get("sources", [])),
        )
        return QueryResponse(**result)
    except RagPipelineError as exc:
        logger.warning("query.invalid error=%s", str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("query.failed")
        raise HTTPException(status_code=500, detail="Query failed")
