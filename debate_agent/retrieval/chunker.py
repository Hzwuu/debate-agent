"""Natural-boundary chunking with CJK sentence awareness and provenance."""

from __future__ import annotations

from dataclasses import dataclass
import re
from collections.abc import Sequence


@dataclass(frozen=True, slots=True)
class EvidenceChunk:
    """A source fragment with enough metadata to be cited accurately."""

    content: str
    page_number: int | None
    metadata: dict[str, object]


_SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？；.!?;])\s*")
_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s+|第[一二三四五六七八九十百千万0-9]+[章节部分]|\d+(?:\.\d+)*[.、\s])(.+?)\s*$"
)


class TextChunker:
    """Create 500–800-character evidence chunks without losing page references."""

    def __init__(
        self,
        target_chars: int = 650,
        max_chars: int = 800,
        overlap_chars: int = 100,
    ) -> None:
        if target_chars < 1 or max_chars < target_chars or overlap_chars < 0:
            raise ValueError(
                "Chunk sizes must be positive and target cannot exceed max."
            )
        self.target_chars = target_chars
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def chunk_text(self, text: str) -> list[EvidenceChunk]:
        """Split plain text as a one-page source."""
        return self.chunk_pages([text])

    def chunk_pages(self, pages: Sequence[str]) -> list[EvidenceChunk]:
        """Chunk each page independently so page citations stay truthful."""
        chunks: list[EvidenceChunk] = []
        for page_number, page in enumerate(pages, start=1):
            chunks.extend(self._chunk_page(page, page_number))
        return chunks

    def _chunk_page(self, page: str, page_number: int) -> list[EvidenceChunk]:
        normalized = page.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not normalized:
            return []
        heading, body = self._heading_and_body(normalized)
        if len(body) <= self.max_chars:
            return [self._evidence_chunk(body, page_number, heading)]
        units = self._units(body)
        drafts: list[str] = []
        current = ""
        for unit in units:
            for piece in self._split_oversized(unit):
                if not current:
                    current = piece
                elif len(current) + len(piece) <= self.target_chars:
                    current += piece
                else:
                    drafts.append(current)
                    overlap_size = min(
                        self.overlap_chars, max(0, self.max_chars - len(piece))
                    )
                    overlap = current[-overlap_size:] if overlap_size else ""
                    current = overlap + piece
        if current:
            drafts.append(current)
        if len(drafts) > 1 and len(drafts[-1]) < self.target_chars // 2:
            tail_without_overlap = (
                drafts[-1][self.overlap_chars :] if self.overlap_chars else drafts[-1]
            )
            if len(drafts[-2]) + len(tail_without_overlap) <= self.max_chars:
                drafts[-2] += tail_without_overlap
                drafts.pop()
        return [
            self._evidence_chunk(draft, page_number, heading)
            for draft in drafts
            if draft.strip()
        ]

    @staticmethod
    def _heading_and_body(text: str) -> tuple[str | None, str]:
        lines = text.split("\n")
        heading: str | None = None
        remaining: list[str] = []
        for line in lines:
            match = _HEADING.match(line)
            if match:
                heading = match.group(1).strip()
                continue
            remaining.append(line)
        body = "\n".join(remaining).strip()
        return heading, body or text

    @staticmethod
    def _units(text: str) -> list[str]:
        paragraphs = [
            part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()
        ]
        units: list[str] = []
        for paragraph in paragraphs:
            sentences = [
                piece for piece in _SENTENCE_BOUNDARY.split(paragraph) if piece
            ]
            units.extend(sentences or [paragraph])
        return units

    def _split_oversized(self, unit: str) -> list[str]:
        if len(unit) <= self.max_chars:
            return [unit]
        pieces: list[str] = []
        remaining = unit
        while len(remaining) > self.max_chars:
            split_at = max(
                remaining.rfind(mark, 0, self.max_chars)
                for mark in ("。", "！", "？", "；", ".", "!", "?", ";", "，", ",", " ")
            )
            split_at = (
                split_at + 1 if split_at > self.max_chars // 2 else self.max_chars
            )
            pieces.append(remaining[:split_at])
            remaining = remaining[split_at:]
        if remaining:
            pieces.append(remaining)
        return pieces

    @staticmethod
    def _evidence_chunk(
        content: str, page_number: int, heading: str | None
    ) -> EvidenceChunk:
        metadata: dict[str, object] = {"page_number": page_number}
        if heading:
            metadata["heading"] = heading
        return EvidenceChunk(
            content=content, page_number=page_number, metadata=metadata
        )
