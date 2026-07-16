"""Tests for application settings and logging safeguards."""

from __future__ import annotations

import logging
from io import StringIO
from pathlib import Path

import pytest
from pydantic import SecretStr
from pydantic import ValidationError

from debate_agent.config import Settings
from debate_agent.logging_config import RedactSensitiveDataFilter, configure_logging


@pytest.fixture(autouse=True)
def isolate_settings_and_package_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep environment and package logger state from leaking between tests."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)

    logger = logging.getLogger("debate_agent")
    original_handlers = logger.handlers[:]
    original_handler_filters = {
        handler: handler.filters[:] for handler in original_handlers
    }
    original_filters = logger.filters[:]
    original_level = logger.level
    original_propagate = logger.propagate
    logger.handlers.clear()
    logger.filters.clear()

    yield

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    for handler in original_handlers:
        logger.addHandler(handler)
        handler.filters[:] = original_handler_filters[handler]
    logger.filters[:] = original_filters
    logger.setLevel(original_level)
    logger.propagate = original_propagate


def test_settings_default_to_offline_mock_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default configuration is runnable without a cloud connection."""
    monkeypatch.chdir(tmp_path)
    settings = Settings()

    assert settings.model_backend == "mock"
    assert settings.effective_judge_backend == "mock"
    assert settings.cloud_model_required is False
    assert settings.max_concurrent_model_calls == 1


def test_cloud_model_settings_require_complete_cloud_configuration() -> None:
    """Selecting a real cloud model fails fast without cloud credentials."""
    with pytest.raises(ValidationError, match="Cloud model configuration"):
        Settings(_env_file=None, model_backend="cloud")


def test_settings_load_env_file_ignore_unknown_fields_and_allow_temp_paths(
    tmp_path: Path,
) -> None:
    """Environment overrides produce typed paths without rejecting extra values."""
    database_path = tmp_path / "debates.db"
    documents_path = tmp_path / "documents"
    vector_db_path = tmp_path / "vectors"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            (
                "MODEL_BACKEND=local",
                "JUDGE_BACKEND=local",
                f"DATABASE_URL=sqlite:///{database_path.as_posix()}",
                f"DOCUMENTS_PATH={documents_path.as_posix()}",
                f"VECTOR_DB_PATH={vector_db_path.as_posix()}",
                "UNRELATED_SETTING=ignored",
            )
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.model_backend == "local"
    assert settings.database_url == f"sqlite:///{database_path.as_posix()}"
    assert settings.documents_path == documents_path
    assert settings.vector_db_path == vector_db_path


def test_settings_keep_api_keys_secret() -> None:
    """API-key settings are represented by Pydantic secret values."""
    settings = Settings(_env_file=None, cloud_model_api_key="top-secret")

    assert isinstance(settings.cloud_model_api_key, SecretStr)
    assert "top-secret" not in str(settings.cloud_model_api_key)


def test_logging_redacts_authorization_and_api_keys_without_duplicate_handlers() -> None:
    """Configured log records never retain authorization or API-key secrets."""
    logger = logging.getLogger("debate_agent")
    logger.handlers.clear()

    configure_logging("INFO")
    configure_logging("DEBUG")

    assert len(logger.handlers) == 1

    record = logger.makeRecord(
        logger.name,
        logging.INFO,
        __file__,
        1,
        "Authorization: Bearer header-secret api_key=%s cloud_model_api_key=cloud-secret",
        ("plain-secret",),
        None,
        extra={
            "api_key": "extra-secret",
            "cloud_model_api_key": "cloud-extra-secret",
            "headers": {"Authorization": "Bearer nested-secret"},
        },
    )
    redact_filter = RedactSensitiveDataFilter()

    assert redact_filter.filter(record)
    assert "header-secret" not in record.getMessage()
    assert "plain-secret" not in record.getMessage()
    assert "cloud-secret" not in record.getMessage()
    assert record.api_key == "[REDACTED]"
    assert record.cloud_model_api_key == "[REDACTED]"
    assert record.headers["Authorization"] == "[REDACTED]"


def test_configured_logging_redacts_traceback_text_for_handler_output() -> None:
    """Exception output sent to a handler cannot expose cloud API-key text."""
    logger = logging.getLogger("debate_agent")
    output = StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    configure_logging("INFO")

    try:
        raise RuntimeError(
            "cloud_model_api_key=traceback-credential; operation=judge"
        )
    except RuntimeError:
        logger.exception("judge failed request_id=42")

    rendered = output.getvalue()
    assert "traceback-credential" not in rendered
    assert "RuntimeError" in rendered
    assert "operation=judge" in rendered
    assert "request_id=42" in rendered


def test_configure_logging_protects_preexisting_package_handlers() -> None:
    """Existing package handlers receive redacted records after configuration."""
    logger = logging.getLogger("debate_agent")
    output = StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    configure_logging("INFO")

    logger.getChild("judge").error(
        "Authorization: Basic basic-credential; request_id=42"
    )

    rendered = output.getvalue()
    assert "basic-credential" not in rendered
    assert "Authorization: [REDACTED]" in rendered
    assert "request_id=42" in rendered


def test_configure_logging_protects_preexisting_child_handlers() -> None:
    """Handlers owned by existing child loggers receive redacted records."""
    parent_logger = logging.getLogger("debate_agent")
    child_logger = parent_logger.getChild("child")
    original_filters = child_logger.filters[:]
    output = StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(logging.Formatter("%(message)s"))
    child_logger.addHandler(handler)
    try:
        configure_logging("INFO")
        child_logger.error(
            "Authorization: Basic child-handler-credential; request_id=42"
        )

        rendered = output.getvalue()
        assert "child-handler-credential" not in rendered
        assert "Authorization: [REDACTED]" in rendered
        assert "request_id=42" in rendered
    finally:
        child_logger.removeHandler(handler)
        child_logger.filters[:] = original_filters


def test_configured_logging_redacts_stack_info_in_handler_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stack-info text appended by formatters cannot expose API-key values."""
    logger = logging.getLogger("debate_agent")
    output = StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    configure_logging("INFO")
    monkeypatch.setattr(
        logger,
        "findCaller",
        lambda *args, **kwargs: (
            __file__,
            1,
            "test_stack_info",
            "Stack (most recent call last):\n"
            "cloud_model_api_key=stack-credential\n",
        ),
    )

    logger.error("stack capture", stack_info=True)

    rendered = output.getvalue()
    assert "stack-credential" not in rendered
    assert "stack capture" in rendered
    assert "cloud_model_api_key=[REDACTED]" in rendered
    assert "Stack (most recent call last)" in rendered


def test_configured_logging_keeps_redacted_output_idempotent() -> None:
    """Logger and handler filters never add a second redaction bracket."""
    logger = logging.getLogger("debate_agent")
    output = StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    configure_logging("INFO")

    logger.error("Authorization: Basic idempotence-credential; request_id=42")

    rendered = output.getvalue()
    assert "idempotence-credential" not in rendered
    assert "[REDACTED]]" not in rendered
    assert rendered == "Authorization: [REDACTED]; request_id=42\n"


def test_logging_redacts_canonical_sensitive_key_families() -> None:
    """Case and separator variants of sensitive keys are redacted everywhere."""
    logger = logging.getLogger("debate_agent")
    record = logger.makeRecord(
        logger.name,
        logging.INFO,
        __file__,
        1,
        (
            'Authorization: Basic basic-credential; '
            '{"Authorization": "Bearer json-credential"}; '
            "api key=spaced-api-key access-token=token-credential "
            "password=password-credential request_id=42"
        ),
        (),
        None,
        extra={
            "cloudApiKey": "cloud-api-key",
            "clientSecret": "client-secret",
            "access_token": "access-token",
            "serviceCredential": "service-credential",
            "db-password": "database-password",
            "document_id": "doc-42",
        },
    )

    assert RedactSensitiveDataFilter().filter(record)
    rendered = record.getMessage()
    for sensitive_value in (
        "basic-credential",
        "json-credential",
        "spaced-api-key",
        "token-credential",
        "password-credential",
    ):
        assert sensitive_value not in rendered
    assert '{"Authorization": "[REDACTED]"}' in rendered
    assert "request_id=42" in rendered
    assert record.cloudApiKey == "[REDACTED]"
    assert record.clientSecret == "[REDACTED]"
    assert record.access_token == "[REDACTED]"
    assert record.serviceCredential == "[REDACTED]"
    assert record.__dict__["db-password"] == "[REDACTED]"
    assert record.document_id == "doc-42"


def test_logging_redacts_textual_secret_assignments() -> None:
    """Plain-text secret assignments are masked without changing unrelated text."""
    logger = logging.getLogger("debate_agent")
    record = logger.makeRecord(
        logger.name,
        logging.INFO,
        __file__,
        1,
        "event=completed secret=leaked-value request_id=42",
        (),
        None,
    )

    assert RedactSensitiveDataFilter().filter(record)
    assert "leaked-value" not in record.getMessage()
    assert record.getMessage() == "event=completed secret=[REDACTED] request_id=42"


def test_logging_redacts_structured_secret_fields() -> None:
    """Structured log records cannot expose generic secret fields."""
    logger = logging.getLogger("debate_agent")
    record = logger.makeRecord(
        logger.name,
        logging.INFO,
        __file__,
        1,
        "document processed",
        (),
        None,
        extra={"secret": "leaked-value", "document_id": "doc-42"},
    )

    assert RedactSensitiveDataFilter().filter(record)
    assert record.secret == "[REDACTED]"
    assert record.document_id == "doc-42"
