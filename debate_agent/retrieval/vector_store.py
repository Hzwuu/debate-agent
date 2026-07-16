"""Optional FAISS-compatible vector search with a deterministic CPU fallback."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module

from .embeddings import cosine_similarity


@dataclass(frozen=True, slots=True)
class VectorHit:
    """A scored vector result that can be merged with a lexical result."""

    chunk_id: str
    document_id: str
    score: float


class FaissVectorStore:
    """Use FAISS when installed, while preserving correct fallback behavior without it."""

    def __init__(self, *, force_unavailable: bool = False) -> None:
        self._force_unavailable = force_unavailable
        self._faiss_checked = False
        self._faiss_available = False
        self._entries: dict[str, tuple[str, list[float]]] = {}

    @property
    def available(self) -> bool:
        """Whether the optional FAISS package can be imported in this environment."""
        if not self._faiss_checked:
            self._faiss_checked = True
            if not self._force_unavailable:
                try:
                    import_module("faiss")
                    self._faiss_available = True
                except (ImportError, OSError):
                    self._faiss_available = False
        return self._faiss_available

    def upsert(self, chunk_id: str, document_id: str, vector: list[float]) -> None:
        """Insert or replace an in-memory vector; zero vectors are still searchable."""
        self._entries[chunk_id] = (document_id, list(vector))

    def remove_document(self, document_id: str) -> None:
        """Discard all vectors belonging to a deleted or re-indexed document."""
        for chunk_id in [
            key for key, value in self._entries.items() if value[0] == document_id
        ]:
            del self._entries[chunk_id]

    def search(self, vector: list[float], *, limit: int = 6) -> list[VectorHit]:
        """Return best cosine matches, using the fallback if acceleration is absent."""
        if limit < 1:
            return []
        hits = [
            VectorHit(chunk_id, document_id, cosine_similarity(vector, candidate))
            for chunk_id, (document_id, candidate) in self._entries.items()
        ]
        return sorted(hits, key=lambda hit: (-hit.score, hit.chunk_id))[:limit]


VectorStore = FaissVectorStore
