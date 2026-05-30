from typing import TypedDict

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


class TextChunk(TypedDict):
    text: str
    chunk_id: int


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Split raw text into fixed-size overlapping chunks for the RAG pipeline."""
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")

    chunks: list[TextChunk] = []
    step = chunk_size - overlap
    start = 0
    chunk_id = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append({"text": text[start:end], "chunk_id": chunk_id})
        chunk_id += 1
        if end >= len(text):
            break
        start += step

    return chunks
