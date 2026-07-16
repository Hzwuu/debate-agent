"""High-level ingest, search, context construction, and deletion for evidence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from debate_agent.storage.models import Document
from debate_agent.storage.repositories import DebateRepository

from .chunker import TextChunker
from .document_reader import DocumentReader, storage_filename
from .embeddings import HashEmbedding
from .keyword_store import KeywordStore
from .vector_store import FaissVectorStore


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Retrieved evidence plus source metadata usable by prompts and citation checks."""

    chunk_id: str
    document_id: str
    filename: str
    content: str
    page_number: int | None
    metadata: dict[str, object]
    score: float

    def evidence(self, number: int) -> dict[str, object]:
        """Render this result in the stable identifier format expected by debaters."""
        return {
            "id": f"资料{number}",
            "content": self.content,
            "document_id": self.document_id,
            "filename": self.filename,
            "page_number": self.page_number,
        }


class RetrievalService:
    """Own retrieval policy while reusing the repository's documents, chunks, and FTS rows."""

    def __init__(
        self,
        repository: DebateRepository,
        *,
        documents_path: Path | str = Path("./data/documents"),
        max_upload_bytes: int = 10_485_760,
        reader: DocumentReader | None = None,
        chunker: TextChunker | None = None,
        embedding: HashEmbedding | None = None,
        vector_store: FaissVectorStore | None = None,
    ) -> None:
        self.repository = repository
        self.documents_path = Path(documents_path)
        self.reader = reader or DocumentReader(max_upload_bytes)
        self.chunker = chunker or TextChunker()
        self.embedding = embedding or HashEmbedding()
        self.vector_store = vector_store or FaissVectorStore()
        self.keyword_store = KeywordStore(repository)

    def ingest(self, filename: str, payload: bytes | bytearray | BinaryIO) -> Document:
        """Validate, persist under a UUID-only name, chunk, index, and return metadata."""
        extracted = self.reader.read(filename, payload)
        document = self.repository.create_document(
            filename=extracted.filename,
            content_type=extracted.content_type,
            size_bytes=extracted.size_bytes,
            page_count=extracted.page_count,
            source_text=extracted.source_text,
        )
        destination = self.documents_path / storage_filename(
            document.id, extracted.filename
        )
        try:
            self.documents_path.mkdir(parents=True, exist_ok=True)
            if destination.parent.resolve() != self.documents_path.resolve():
                raise ValueError("Refusing to write outside the document store.")
            # Persist normalized text rather than the original executable container;
            # it is only a cache because the database owns the evidence record.
            destination.write_text(extracted.source_text, encoding="utf-8")
            chunks = self.chunker.chunk_pages(extracted.pages)
            self.repository.replace_chunks(
                document.id,
                [
                    {
                        "content": chunk.content,
                        "page_number": chunk.page_number,
                        "metadata": chunk.metadata,
                    }
                    for chunk in chunks
                ],
            )
            self.reindex_document(document.id)
        except Exception:
            destination.unlink(missing_ok=True)
            self.repository.delete_document(document.id)
            raise
        return document

    def reindex_document(self, document_id: str) -> None:
        """Synchronize optional vector entries with the current database chunks."""
        self.vector_store.remove_document(document_id)
        for chunk in self.repository.list_chunks(document_id):
            self.vector_store.upsert(
                chunk.id, document_id, self.embedding.embed(chunk.content)
            )

    def list_documents(self) -> list[Document]:
        """List the storage-owned document metadata in upload order."""
        return self.repository.list_documents()

    def list(self) -> list[Document]:
        """List document metadata through the compact service API."""
        return self.list_documents()

    def delete(self, document_id: str) -> bool:
        """Remove the database source, indexes, and UUID-named local cache file."""
        document = next(
            (
                item
                for item in self.repository.list_documents()
                if item.id == document_id
            ),
            None,
        )
        deleted = self.repository.delete_document(document_id)
        if not deleted:
            return False
        self.vector_store.remove_document(document_id)
        if document is not None:
            (
                self.documents_path / storage_filename(document_id, document.filename)
            ).unlink(missing_ok=True)
        return True

    def search(
        self, query: str, *, limit: int = 6, use_vector: bool = True
    ) -> list[SearchResult]:
        """Hybrid-merge lexical and optional vector results, deduplicated by chunk ID."""
        if not query.strip() or limit < 1:
            return []
        chunk_map: dict[str, tuple[object, Document]] = {}
        for document in self.repository.list_documents():
            for chunk in self.repository.list_chunks(document.id):
                chunk_map[chunk.id] = (chunk, document)
        combined: dict[str, float] = {}
        for hit in self.keyword_store.search(query, limit=limit * 2):
            combined[hit.chunk_id] = combined.get(hit.chunk_id, 0.0) + hit.score
        if use_vector:
            vector = self.embedding.embed(query)
            for hit in self.vector_store.search(vector, limit=limit * 2):
                combined[hit.chunk_id] = combined.get(hit.chunk_id, 0.0) + hit.score
        results: list[SearchResult] = []
        for chunk_id, score in sorted(
            combined.items(), key=lambda item: (-item[1], item[0])
        ):
            item = chunk_map.get(chunk_id)
            if item is None:
                continue
            chunk, document = item
            results.append(
                SearchResult(
                    chunk_id=chunk.id,  # type: ignore[union-attr]
                    document_id=document.id,
                    filename=document.filename,
                    content=chunk.content,  # type: ignore[union-attr]
                    page_number=chunk.page_number,  # type: ignore[union-attr]
                    metadata=dict(chunk.metadata_json),  # type: ignore[union-attr]
                    score=score,
                )
            )
            if len(results) == limit:
                break
        return results

    def build_evidence(
        self, query: str, *, limit: int = 6, use_retrieval: bool = True
    ) -> list[dict[str, object]]:
        """Make the exact evidence snapshot that citation validation should receive."""
        if not use_retrieval:
            return []
        return [
            result.evidence(number)
            for number, result in enumerate(self.search(query, limit=limit), 1)
        ]

    def build_context(
        self, query: str, *, limit: int = 6, use_retrieval: bool = True
    ) -> str:
        """Render evidence as stable ``[资料N]`` blocks, or a harmless empty string."""
        blocks = []
        for evidence in self.build_evidence(
            query, limit=limit, use_retrieval=use_retrieval
        ):
            source = f"{evidence['filename']}"
            if evidence["page_number"] is not None:
                source += f" 第{evidence['page_number']}页"
            blocks.append(f"[{evidence['id']}] {evidence['content']}\n来源：{source}")
        return "\n\n".join(blocks)
