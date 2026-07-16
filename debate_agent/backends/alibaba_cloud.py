"""Configuration-specific adapter for Alibaba Cloud's compatible endpoint."""

from __future__ import annotations

from debate_agent.backends.openai_compatible import OpenAICompatibleBackend
from debate_agent.config import Settings


class AlibabaCloudBackend(OpenAICompatibleBackend):
    """Create an OpenAI-compatible adapter from cloud-model settings."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(
            base_url=settings.cloud_model_base_url,
            api_key=settings.cloud_model_api_key,
            model=settings.cloud_model_name,
            temperature=settings.cloud_model_temperature,
            max_tokens=settings.cloud_model_max_tokens,
            timeout=settings.cloud_model_timeout,
        )
