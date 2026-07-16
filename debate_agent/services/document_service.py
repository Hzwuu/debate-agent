"""Pydantic-only document ingest and management use cases."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from debate_agent.schemas import DocumentResponse, DocumentsResponse

if TYPE_CHECKING:
    from debate_agent.services import AppContainer


class DocumentService:
    """Delegate document operations to retrieval without exposing ORM records."""

    def __init__(self, container: "AppContainer") -> None:
        self.container = container

    async def ingest_upload(self, filename: str, payload: bytes) -> DocumentResponse:
        """Securely ingest a browser upload after its body has been read once."""
        return self._document_schema(self.container.retrieval.ingest(filename, payload))

    async def ingest_path(self, path: Path | str) -> DocumentResponse:
        """Ingest an explicitly user-selected local file through the same validation."""
        source = Path(path)
        return await self.ingest_upload(source.name, source.read_bytes())

    async def list_documents(self) -> DocumentsResponse:
        """List stable document metadata without returning storage implementations."""
        return DocumentsResponse(
            documents=[
                self._document_schema(document)
                for document in self.container.retrieval.list_documents()
            ]
        )

    async def delete(self, document_id: str) -> bool:
        """Delete one document and return whether it existed."""
        return self.container.retrieval.delete(document_id)

    @staticmethod
    def _document_schema(document: object) -> DocumentResponse:
        return DocumentResponse.model_validate(
            {
                "document_id": getattr(document, "id"),
                "filename": getattr(document, "filename"),
                "content_type": getattr(document, "content_type"),
                "size_bytes": getattr(document, "size_bytes"),
                "page_count": getattr(document, "page_count"),
                "created_at": getattr(document, "created_at"),
            }
        )
