"""Logging setup with best-effort secret redaction."""

from __future__ import annotations

import logging
import re
import threading
import traceback
from collections.abc import Mapping
from typing import Any


_CONFIGURE_LOCK = threading.Lock()
_HANDLER_MARKER = "_debate_agent_handler"
_FILTER_MARKER = "_debate_agent_redaction_filter"
_REDACTED = "[REDACTED]"
_AUTHORIZATION_PATTERN = re.compile(
    r"(?ix)"
    r"(?P<prefix>(?<!\w)[\"']?authorization[\"']?\s*[:=]\s*)"
    r"(?P<value>\[REDACTED\]|\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^\n,;}\]]+)"
)
_FIELD_VALUE_PATTERN = re.compile(
    r"(?ix)"
    r"(?P<prefix>(?<!\w)[\"']?(?P<key>[a-z][a-z0-9_. -]*?)[\"']?\s*[:=]\s*)"
    r"(?P<value>\[REDACTED\]|\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^\s,;}\]]+)"
)
_SENSITIVE_FIELD_FAMILIES = (
    "authorization",
    "apikey",
    "secret",
    "token",
    "credential",
    "password",
)
_BUILTIN_RECORD_FIELDS = frozenset(logging.makeLogRecord({}).__dict__)


def _canonicalize_field_name(name: str) -> str:
    """Normalize case and separators before identifying sensitive fields."""
    return "".join(character for character in name.casefold() if character.isalnum())


def _is_sensitive_field(name: object) -> bool:
    """Return whether a structured logging field name identifies a secret."""
    if not isinstance(name, str):
        return False
    canonical_name = _canonicalize_field_name(name)
    return canonical_name.endswith(_SENSITIVE_FIELD_FAMILIES)


def _redacted_value(value: str) -> str:
    """Replace a value while retaining JSON-style quote delimiters when present."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return f"{value[0]}{_REDACTED}{value[0]}"
    return _REDACTED


def _redact_authorization_match(match: re.Match[str]) -> str:
    """Redact an Authorization value, including its scheme and credentials."""
    return f"{match['prefix']}{_redacted_value(match['value'])}"


def _redact_field_match(match: re.Match[str]) -> str:
    """Redact textual assignments only when their normalized key is sensitive."""
    if not _is_sensitive_field(match["key"]):
        return f"{match['prefix']}{_redact_text(match['value'])}"
    return f"{match['prefix']}{_redacted_value(match['value'])}"


def _redact_text(value: str) -> str:
    """Mask known secret-bearing fragments in a rendered log message."""
    value = _AUTHORIZATION_PATTERN.sub(_redact_authorization_match, value)
    return _FIELD_VALUE_PATTERN.sub(_redact_field_match, value)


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
        if record.exc_info:
            record.exc_text = _redact_text(
                "".join(traceback.format_exception(*record.exc_info))
            )
        elif record.exc_text:
            record.exc_text = _redact_text(record.exc_text)
        if record.stack_info:
            record.stack_info = _redact_text(record.stack_info)

        for name, value in tuple(record.__dict__.items()):
            if name not in _BUILTIN_RECORD_FIELDS:
                record.__dict__[name] = _redact_value(value, field_name=name)
        return True


def _has_redaction_filter(filters: list[logging.Filter]) -> bool:
    """Return whether a logger or handler already has this redaction filter."""
    return any(getattr(log_filter, _FILTER_MARKER, False) for log_filter in filters)


def _add_redaction_filter(target: logging.Filterer) -> None:
    """Attach one marked redaction filter to a logger or handler."""
    if _has_redaction_filter(target.filters):
        return
    redaction_filter = RedactSensitiveDataFilter()
    setattr(redaction_filter, _FILTER_MARKER, True)
    target.addFilter(redaction_filter)


def _package_loggers(logger: logging.Logger) -> list[logging.Logger]:
    """Return the package logger and every existing named descendant logger."""
    prefix = f"{logger.name}."
    descendants = [logger]
    descendants.extend(
        candidate
        for name, candidate in logger.manager.loggerDict.items()
        if name.startswith(prefix) and isinstance(candidate, logging.Logger)
    )
    return descendants


def configure_logging(level: str | int = "INFO") -> logging.Logger:
    """Configure the package logger once and return it for application use."""
    logger = logging.getLogger("debate_agent")
    with _CONFIGURE_LOCK:
        logger.setLevel(level)
        logger.propagate = False
        for package_logger in _package_loggers(logger):
            _add_redaction_filter(package_logger)
            for handler in package_logger.handlers:
                _add_redaction_filter(handler)
        if not any(getattr(handler, _HANDLER_MARKER, False) for handler in logger.handlers):
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
            )
            _add_redaction_filter(handler)
            setattr(handler, _HANDLER_MARKER, True)
            logger.addHandler(handler)
    return logger
