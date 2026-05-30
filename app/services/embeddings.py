import os
from typing import TypedDict

from openai import OpenAI
from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

EMBEDDING_MODEL = "text-embedding-3-small"


class ChunkEmbedding(TypedDict):
    chunk: str
    embedding: list[float]


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


def _get_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EmbeddingError("OPENAI_API_KEY environment variable is not set")
    return OpenAI(api_key=api_key)


def embed_chunks(chunks: list[str]) -> list[ChunkEmbedding]:
    """Generate embeddings for text chunks; output order matches input order."""
    if not chunks:
        return []

    client = _get_client()

    try:
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=chunks)
    except AuthenticationError as exc:
        raise EmbeddingError("Invalid OpenAI API key") from exc
    except RateLimitError as exc:
        raise EmbeddingError("OpenAI rate limit exceeded") from exc
    except APIConnectionError as exc:
        raise EmbeddingError("Failed to connect to OpenAI API") from exc
    except APIStatusError as exc:
        raise EmbeddingError(f"OpenAI API error: {exc.message}") from exc
    except Exception as exc:
        raise EmbeddingError("Failed to generate embeddings") from exc

    ordered = sorted(response.data, key=lambda item: item.index)
    if len(ordered) != len(chunks):
        raise EmbeddingError("Embedding count does not match input chunk count")

    return [
        {"chunk": chunks[item.index], "embedding": item.embedding}
        for item in ordered
    ]
