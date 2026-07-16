"""Typed application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Application settings with safe local defaults.

    Values come from process environment variables and, by default, a ``.env``
    file in the current working directory. Unknown environment-file fields are
    ignored so deployment-specific values do not prevent startup.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    model_backend: Literal["mock", "local", "cloud"] = "mock"
    judge_backend: Literal["local", "cloud"] = "cloud"

    local_model_base_url: str = "http://localhost:11434/v1"
    local_model_api_key: SecretStr = Field(default_factory=lambda: SecretStr("local"))
    local_model_name: str = "your-local-model"
    local_model_temperature: float = Field(default=0.4, ge=0, le=2)
    local_model_max_tokens: int = Field(default=1000, ge=1)
    local_model_timeout: float = Field(default=120, gt=0)

    cloud_model_base_url: str = ""
    cloud_model_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    cloud_model_name: str = ""
    cloud_model_temperature: float = Field(default=0.2, ge=0, le=2)
    cloud_model_max_tokens: int = Field(default=1800, ge=1)
    cloud_model_timeout: float = Field(default=120, gt=0)
    model_max_retries: int = Field(default=2, ge=0)

    embedding_backend: Literal["local", "cloud"] = "local"
    embedding_model: str = ""
    embedding_device: str = "cpu"

    database_url: str = "sqlite:///./data/debate.db"
    vector_db_path: Path = Path("./data/vector_store")
    documents_path: Path = Path("./data/documents")

    default_debate_rounds: int = Field(default=2, ge=1, le=5)
    default_retrieval_top_k: int = Field(default=6, ge=1)
    max_context_chars: int = Field(default=16000, ge=1)
    local_max_context_chars: int = Field(default=8000, ge=1)
    max_concurrent_model_calls: int = Field(default=1, ge=1, le=1)
    max_upload_bytes: int = Field(default=10_485_760, ge=1)
    log_level: LogLevel = "INFO"

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> object:
        """Accept conventional lower-case environment values while storing uppercase."""
        return value.upper() if isinstance(value, str) else value
