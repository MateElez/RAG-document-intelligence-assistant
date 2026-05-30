from typing import TypedDict

import faiss
import numpy as np

from app.services.embeddings import ChunkEmbedding


class SearchResult(TypedDict):
    text: str
    score: float


class VectorStoreError(Exception):
    """Raised when vector store operations fail."""


class VectorStore:
    """In-memory FAISS index for chunk embeddings and text."""

    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP | None = None
        self._texts: list[str] = []
        self._dimension: int | None = None

    @property
    def size(self) -> int:
        return len(self._texts)

    def add_embeddings(self, chunks_with_vectors: list[ChunkEmbedding]) -> None:
        if not chunks_with_vectors:
            return

        texts: list[str] = []
        vectors: list[list[float]] = []

        for item in chunks_with_vectors:
            text = item.get("chunk")
            embedding = item.get("embedding")
            if not isinstance(text, str) or not text:
                raise VectorStoreError("Each item must include non-empty chunk text")
            if not isinstance(embedding, list) or not embedding:
                raise VectorStoreError("Each item must include a non-empty embedding vector")
            texts.append(text)
            vectors.append(embedding)

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise VectorStoreError("Embeddings must form a 2D matrix")

        dimension = matrix.shape[1]
        if dimension == 0:
            raise VectorStoreError("Embedding dimension must be positive")

        if self._dimension is None:
            self._dimension = dimension
            self._index = faiss.IndexFlatIP(dimension)
        elif dimension != self._dimension:
            raise VectorStoreError(
                f"Embedding dimension {dimension} does not match index dimension {self._dimension}"
            )

        faiss.normalize_L2(matrix)
        self._index.add(matrix)
        self._texts.extend(texts)

    def search(self, query_vector: list[float], top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            raise VectorStoreError("top_k must be positive")
        if self._index is None or self.size == 0:
            return []
        if not query_vector:
            raise VectorStoreError("Query vector must not be empty")

        query = np.asarray([query_vector], dtype=np.float32)
        if query.shape[1] != self._dimension:
            raise VectorStoreError(
                f"Query dimension {query.shape[1]} does not match index dimension {self._dimension}"
            )

        faiss.normalize_L2(query)
        k = min(top_k, self.size)
        scores, indices = self._index.search(query, k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append({"text": self._texts[idx], "score": float(score)})

        return results
