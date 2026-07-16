"""Tests for application settings and logging safeguards."""

from __future__ import annotations

import logging

from pathlib import Path

from pydantic import SecretStr

from debate_agent.config import Settings
from debate_agent.logging_config import RedactSensitiveDataFilter, configure_logging


def test_settings_default_to_mock_backend_and_one_concurrent_model_call() -> None:
    """Safe defaults use the mock backend and serialize model calls."""
    settings = Settings(_env_file=None)

    assert settings.model_backend == "mock"
    assert settings.judge_backend == "cloud"
    assert settings.max_concurrent_model_calls == 1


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
