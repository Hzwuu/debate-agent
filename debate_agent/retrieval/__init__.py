"""Safe document retrieval primitives for evidence-bounded debates."""

from .citation_validator import CitationValidator
from .chunker import EvidenceChunk, TextChunker
from .document_reader import DocumentReadError, DocumentReader, ExtractedDocument
from .service import RetrievalService, SearchResult

__all__ = [
    "CitationValidator",
    "DocumentReadError",
    "DocumentReader",
    "EvidenceChunk",
    "ExtractedDocument",
    "RetrievalService",
    "SearchResult",
    "TextChunker",
]
