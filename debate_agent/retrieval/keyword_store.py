"""Bound-parameter SQLite FTS search with a Chinese-friendly lexical fallback."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text

from debate_agent.storage.repositories import DebateRepository

from .embeddings import keyword_tokens


@dataclass(frozen=True, slots=True)
class KeywordHit:
    """One lexical hit returned from FTS or the deterministic fallback scorer."""

    chunk_id: str
    document_id: str
    score: float


class KeywordStore:
    """Search the repository's FTS projection without interpolating user queries into SQL."""

    def __init__(self, repository: DebateRepository) -> None:
        self.repository = repository

    def search(self, query: str, *, limit: int = 6) -> list[KeywordHit]:
        """Return ranked chunks; FTS receives only bound values, never SQL text."""
        tokens = keyword_tokens(query)
        if limit < 1 or not tokens:
            return []
        # Quote tokens inside the FTS expression. The expression itself is still a
        # bound parameter, so quotes/operators in an upload query are data, not SQL.
        match_query = " AND ".join(
            f'"{token.replace(chr(34), "")}"' for token in tokens
        )
        fts_hits: list[KeywordHit] = []
        try:
            with self.repository.database.engine.connect() as connection:
                rows = connection.execute(
                    text(
                        "SELECT chunk_id, document_id, -bm25(chunk_fts) AS score "
                        "FROM chunk_fts WHERE chunk_fts MATCH :query "
                        "ORDER BY bm25(chunk_fts) LIMIT :limit"
                    ),
                    {"query": match_query, "limit": limit},
                ).all()
            fts_hits = [
                KeywordHit(str(row.chunk_id), str(row.document_id), float(row.score))
                for row in rows
            ]
        except Exception:
            # Some FTS builds tokenize CJK as whole spans. The local scorer below
            # remains available; malformed user punctuation must not escape SQL.
            fts_hits = []

        scores: dict[str, KeywordHit] = {hit.chunk_id: hit for hit in fts_hits}
        query_terms = set(tokens)
        for document in self.repository.list_documents():
            for chunk in self.repository.list_chunks(document.id):
                terms = set(keyword_tokens(chunk.content))
                overlap = len(query_terms & terms)
                if overlap:
                    score = overlap / max(len(query_terms), 1)
                    existing = scores.get(chunk.id)
                    if existing is None or score > existing.score:
                        scores[chunk.id] = KeywordHit(chunk.id, document.id, score)
        return sorted(scores.values(), key=lambda hit: (-hit.score, hit.chunk_id))[
            :limit
        ]
