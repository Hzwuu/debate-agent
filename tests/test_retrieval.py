"""End-to-end tests for safe evidence ingest and retrieval."""

from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfWriter

from debate_agent.retrieval.document_reader import DocumentReadError, DocumentReader
from debate_agent.retrieval.service import RetrievalService
from debate_agent.retrieval.vector_store import FaissVectorStore
from debate_agent.storage.database import Database
from debate_agent.storage.repositories import DebateRepository


@pytest.fixture
def retrieval(tmp_path: Path) -> Iterator[RetrievalService]:
    """Build a temporary repository and file store for each behavior test."""
    database = Database(f"sqlite:///{(tmp_path / 'debates.sqlite3').as_posix()}")
    database.initialize()
    service = RetrievalService(
        DebateRepository(database), documents_path=tmp_path / "documents"
    )
    try:
        yield service
    finally:
        database.close()


def test_document_reader_accepts_utf8_text_markdown_and_pdf() -> None:
    """All advertised input types produce extracted source text and page metadata."""
    reader = DocumentReader()
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    stream = BytesIO()
    writer.write(stream)

    text = reader.read("证据.txt", "中文证据".encode())
    markdown = reader.read("notes.md", b"# Heading\n\nEvidence")
    pdf = reader.read("report.pdf", stream.getvalue())

    assert text.pages == ["中文证据"]
    assert markdown.source_text == "# Heading\n\nEvidence"
    assert pdf.page_count == 1


@pytest.mark.parametrize("filename", ["../secret.txt", "folder\\secret.txt", "bad.exe"])
def test_document_reader_rejects_traversal_and_unapproved_extensions(
    filename: str,
) -> None:
    """Upload names cannot choose paths or spoof unsupported files."""
    with pytest.raises(DocumentReadError):
        DocumentReader(max_upload_bytes=10).read(filename, b"evidence")


def test_document_reader_enforces_upload_size_limit() -> None:
    """Oversized payloads are rejected before PDF parsing or persistence."""
    with pytest.raises(DocumentReadError, match="size"):
        DocumentReader(max_upload_bytes=3).read("large.txt", b"four")


def test_ingest_search_context_and_delete_use_persisted_chunks(
    retrieval: RetrievalService, tmp_path: Path
) -> None:
    """Evidence is indexed, labelled for citations, then fully removed on deletion."""
    document = retrieval.ingest(
        "traffic.txt", "拥堵收费能够减少高峰私家车出行。".encode()
    )

    assert document.id
    assert (tmp_path / "documents" / f"{document.id}.txt").exists()
    assert [item.id for item in retrieval.list()] == [document.id]
    results = retrieval.search("拥堵 收费 私家车")
    assert results and results[0].document_id == document.id
    context = retrieval.build_context("拥堵收费")
    assert "[资料1]" in context
    assert "拥堵收费" in context
    assert retrieval.delete(document.id) is True
    assert retrieval.search("拥堵收费") == []
    assert not (tmp_path / "documents" / f"{document.id}.txt").exists()


def test_retrieval_handles_empty_sources_and_rag_disabled(
    retrieval: RetrievalService,
) -> None:
    """Callers may safely use retrieval in an empty knowledge base or turn it off."""
    assert retrieval.search("anything") == []
    assert retrieval.build_context("anything") == ""
    assert retrieval.build_context("anything", use_retrieval=False) == ""


def test_replacing_chunks_and_hybrid_search_deduplicates_a_chunk(
    retrieval: RetrievalService,
) -> None:
    """A lexical and vector hit for one chunk remains one evidence result."""
    document = retrieval.ingest(
        "transport.md", "公交优先可改善城市空气质量和通勤效率。".encode()
    )
    chunks = retrieval.repository.list_chunks(document.id)
    retrieval.repository.replace_chunks(
        document.id,
        [{"content": "公交优先可改善城市空气质量和通勤效率。", "page_number": 1}],
    )
    retrieval.reindex_document(document.id)

    results = retrieval.search("公交 空气质量", use_vector=True)

    assert len({result.chunk_id for result in results}) == len(results)
    assert all(result.chunk_id != chunks[0].id for result in results)


def test_faiss_vector_store_falls_back_cleanly_when_dependency_is_missing() -> None:
    """Optional acceleration never makes baseline retrieval unavailable."""
    store = FaissVectorStore(force_unavailable=True)
    store.upsert("chunk-1", "doc-1", [1.0, 0.0])

    assert store.available is False
    assert store.search([1.0, 0.0], limit=1)[0].chunk_id == "chunk-1"
