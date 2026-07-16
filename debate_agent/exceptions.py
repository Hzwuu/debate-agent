"""Domain-specific errors raised by Debate Agent components."""

from __future__ import annotations


class ModelCallError(RuntimeError):
    """Raised when a model backend request fails."""


class EmptyModelResponseError(ModelCallError):
    """Raised when a model backend returns no usable response."""


class StructuredOutputError(ModelCallError):
    """Raised when model output cannot satisfy the required schema."""


class DocumentSecurityError(ValueError):
    """Raised when an uploaded document violates a safety restriction."""


class DebateNotFoundError(LookupError):
    """Raised when a requested debate identifier does not exist."""


class DebateInterruptedError(RuntimeError):
    """Raised when a debate cannot continue because it was interrupted."""
