"""Logging setup with best-effort secret redaction."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Mapping
from typing import Any


_CONFIGURE_LOCK = threading.Lock()
_HANDLER_MARKER = "_debate_agent_handler"
_REDACTED = "[REDACTED]"
_AUTHORIZATION_PATTERN = re.compile(
    r"(?i)(\bauthorization\s*[:=]\s*)(?:bearer\s+)?(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_API_KEY_PATTERN = re.compile(
    r"(?i)(\b[\"']?[a-z0-9_-]*api[_-]?key[\"']?\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}\]]+)"
)
_SECRET_PATTERN = re.compile(
    r"(?i)(\b[\"']?[a-z0-9_-]*secret[\"']?\s*[:=]\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}\]]+)"
)
_SENSITIVE_FIELD_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "x_api_key",
        "x-api-key",
        "authorization",
        "proxy_authorization",
        "proxy-authorization",
        "secret",
    }
)
_BUILTIN_RECORD_FIELDS = frozenset(logging.makeLogRecord({}).__dict__)


def _is_sensitive_field(name: object) -> bool:
    """Return whether a structured logging field name identifies a secret."""
    if not isinstance(name, str):
        return False
    normalized = name.lower().replace("-", "_")
    return (
        normalized in {field.replace("-", "_") for field in _SENSITIVE_FIELD_NAMES}
        or normalized.endswith(("_api_key", "_apikey", "_secret"))
    )


def _redact_text(value: str) -> str:
    """Mask known secret-bearing fragments in a rendered log message."""
    value = _AUTHORIZATION_PATTERN.sub(rf"\1{_REDACTED}", value)
    value = _API_KEY_PATTERN.sub(rf"\1{_REDACTED}", value)
    return _SECRET_PATTERN.sub(rf"\1{_REDACTED}", value)


def _redact_value(value: Any, *, field_name: object = None) -> Any:
    """Recursively redact sensitive structured log fields."""
    if _is_sensitive_field(field_name):
        return _REDACTED
    if isinstance(value, Mapping):
        return {
            key: _redact_value(item, field_name=key)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    if isinstance(value, str):
        return _redact_text(value)
    return value


class RedactSensitiveDataFilter(logging.Filter):
    """Ensure authorization headers and API keys are absent from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact formatted message content and user-defined record attributes."""
        try:
            message = record.getMessage()
        except (TypeError, ValueError):
            message = str(record.msg)
        record.msg = _redact_text(message)
        record.args = ()

        for name, value in tuple(record.__dict__.items()):
            if name not in _BUILTIN_RECORD_FIELDS:
                record.__dict__[name] = _redact_value(value, field_name=name)
        return True


def configure_logging(level: str | int = "INFO") -> logging.Logger:
    """Configure the package logger once and return it for application use."""
    logger = logging.getLogger("debate_agent")
    with _CONFIGURE_LOCK:
        logger.setLevel(level)
        logger.propagate = False
        if not any(getattr(handler, _HANDLER_MARKER, False) for handler in logger.handlers):
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
            )
            handler.addFilter(RedactSensitiveDataFilter())
            setattr(handler, _HANDLER_MARKER, True)
            logger.addHandler(handler)
    return logger
