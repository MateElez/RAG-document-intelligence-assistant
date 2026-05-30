import logging
import os
from typing import TypedDict

from openai import OpenAI
from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

from app.services.vector_store import VectorStore, VectorStoreError

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
INSUFFICIENT_CONTEXT_ANSWER = "I don't know based on provided documents"

logger = logging.getLogger(__name__)


class RagResponse(TypedDict):
    answer: str
    sources: list[str]


class RagPipelineError(Exception):
    """Raised when the RAG pipeline fails."""


def _get_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RagPipelineError("OPENAI_API_KEY environment variable is not set")
    return OpenAI(api_key=api_key)


def _embed_query(question: str) -> list[float]:
    client = _get_client()
    try:
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=question)
    except AuthenticationError as exc:
        raise RagPipelineError("Invalid OpenAI API key") from exc
    except RateLimitError as exc:
        raise RagPipelineError("OpenAI rate limit exceeded") from exc
    except APIConnectionError as exc:
        raise RagPipelineError("Failed to connect to OpenAI API") from exc
    except APIStatusError as exc:
        raise RagPipelineError(f"OpenAI API error: {exc.message}") from exc
    except Exception as exc:
        raise RagPipelineError("Failed to generate query embedding") from exc

    if not response.data or response.data[0].embedding is None:
        raise RagPipelineError("OpenAI embeddings response was empty")

    return response.data[0].embedding


def _clean_answer(text: str) -> str:
    return (text or "").strip()


def answer_question(
    question: str,
    *,
    store: VectorStore,
    top_k: int = 5,
    chat_model: str = CHAT_MODEL,
) -> RagResponse:
    """
    RAG pipeline:
    1) Embed the question.
    2) Retrieve top-k chunks from FAISS.
    3) Ask the chat model to answer using only retrieved context.
    """
    question = (question or "").strip()
    if not question:
        raise RagPipelineError("Question must not be empty")

    if store.size == 0:
        logger.info("rag.no_context store_empty=true question_len=%d", len(question))
        return {"answer": INSUFFICIENT_CONTEXT_ANSWER, "sources": []}

    query_vector = _embed_query(question)
    try:
        retrieved = store.search(query_vector, top_k=top_k)
    except VectorStoreError as exc:
        raise RagPipelineError(str(exc)) from exc
    sources = [item["text"] for item in retrieved]

    if not sources:
        logger.info(
            "rag.no_context store_empty=false retrieved=0 question_len=%d", len(question)
        )
        return {"answer": INSUFFICIENT_CONTEXT_ANSWER, "sources": []}

    context = "\n\n".join(f"[{i + 1}] {text}" for i, text in enumerate(sources))

    client = _get_client()
    try:
        completion = client.chat.completions.create(
            model=chat_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a question-answering assistant. "
                        "Use ONLY the provided context to answer. "
                        f"If the context is insufficient, reply exactly: {INSUFFICIENT_CONTEXT_ANSWER}"
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion:\n{question}",
                },
            ],
            temperature=0,
        )
    except AuthenticationError as exc:
        raise RagPipelineError("Invalid OpenAI API key") from exc
    except RateLimitError as exc:
        raise RagPipelineError("OpenAI rate limit exceeded") from exc
    except APIConnectionError as exc:
        raise RagPipelineError("Failed to connect to OpenAI API") from exc
    except APIStatusError as exc:
        raise RagPipelineError(f"OpenAI API error: {exc.message}") from exc
    except Exception as exc:
        raise RagPipelineError("Failed to generate answer") from exc

    answer = _clean_answer(completion.choices[0].message.content or "")
    if not answer:
        logger.warning("rag.empty_answer question_len=%d retrieved=%d", len(question), len(sources))
        answer = INSUFFICIENT_CONTEXT_ANSWER

    if answer == INSUFFICIENT_CONTEXT_ANSWER:
        logger.info(
            "rag.insufficient_context question_len=%d retrieved=%d",
            len(question),
            len(sources),
        )
        return {"answer": answer, "sources": []}

    logger.info(
        "rag.ok question_len=%d retrieved=%d answer_len=%d",
        len(question),
        len(sources),
        len(answer),
    )
    return {"answer": answer, "sources": sources}
