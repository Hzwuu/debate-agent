"""Strict, local-only readers for uploaded evidence documents."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePath, PurePosixPath, PureWindowsPath
from typing import BinaryIO

from pypdf import PdfReader


class DocumentReadError(ValueError):
    """Raised when an uploaded document is unsafe or cannot be decoded."""


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    """Validated upload metadata and source text separated into source pages."""

    filename: str
    content_type: str
    size_bytes: int
    pages: list[str]

    @property
    def page_count(self) -> int:
        """Return the number of input pages, including image-only PDF pages."""
        return len(self.pages)

    @property
    def source_text(self) -> str:
        """Join pages without pretending that PDFs do not contain page breaks."""
        return "\n\f\n".join(self.pages)


_CONTENT_TYPES = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".pdf": "application/pdf",
}


def validate_upload_filename(filename: str) -> str:
    """Return a harmless leaf name or reject traversal and malformed names."""
    if not isinstance(filename, str) or not filename or "\x00" in filename:
        raise DocumentReadError("A non-empty upload filename is required.")
    if (
        PurePath(filename).name != filename
        or PurePosixPath(filename).name != filename
        or PureWindowsPath(filename).name != filename
        or "/" in filename
        or "\\" in filename
    ):
        raise DocumentReadError("Upload filename must not contain a path.")
    suffix = PurePath(filename).suffix.lower()
    if suffix not in _CONTENT_TYPES:
        raise DocumentReadError("Only .txt, .md, and .pdf uploads are supported.")
    return filename


def storage_filename(document_id: str, original_filename: str) -> str:
    """Build an ID-only storage name, never incorporating attacker-controlled paths."""
    validate_upload_filename(original_filename)
    return f"{document_id}{PurePath(original_filename).suffix.lower()}"


class DocumentReader:
    """Read small UTF-8 text/Markdown files and local PDF bytes safely."""

    def __init__(self, max_upload_bytes: int = 10_485_760) -> None:
        if max_upload_bytes < 1:
            raise ValueError("max_upload_bytes must be positive")
        self.max_upload_bytes = max_upload_bytes

    def read(
        self, filename: str, payload: bytes | bytearray | BinaryIO
    ) -> ExtractedDocument:
        """Validate and extract an in-memory upload without writing it to disk."""
        safe_filename = validate_upload_filename(filename)
        data = self._read_payload(payload)
        if len(data) > self.max_upload_bytes:
            raise DocumentReadError("Upload exceeds the configured size limit.")
        suffix = PurePath(safe_filename).suffix.lower()
        if suffix == ".pdf":
            pages = self._read_pdf(data)
        else:
            try:
                pages = [data.decode("utf-8-sig")]
            except UnicodeDecodeError as error:
                raise DocumentReadError(
                    "Text and Markdown uploads must be UTF-8."
                ) from error
        return ExtractedDocument(
            filename=safe_filename,
            content_type=_CONTENT_TYPES[suffix],
            size_bytes=len(data),
            pages=pages,
        )

    @staticmethod
    def _read_payload(payload: bytes | bytearray | BinaryIO) -> bytes:
        if isinstance(payload, (bytes, bytearray)):
            return bytes(payload)
        read = getattr(payload, "read", None)
        if not callable(read):
            raise DocumentReadError("Upload payload must be bytes or a binary file.")
        data = read()
        if not isinstance(data, bytes):
            raise DocumentReadError("Upload stream did not return binary data.")
        return data

    @staticmethod
    def _read_pdf(data: bytes) -> list[str]:
        try:
            reader = PdfReader(BytesIO(data), strict=True)
            if reader.is_encrypted:
                raise DocumentReadError("Encrypted PDFs are not supported.")
            return [(page.extract_text() or "").strip() for page in reader.pages]
        except DocumentReadError:
            raise
        except Exception as error:
            raise DocumentReadError("PDF could not be read.") from error


read_document = DocumentReader().read
