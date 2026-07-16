"""Configuration-specific adapter for a local OpenAI-compatible model server."""

from __future__ import annotations

from debate_agent.backends.openai_compatible import OpenAICompatibleBackend
from debate_agent.config import Settings


class LocalBackend(OpenAICompatibleBackend):
    """Create an OpenAI-compatible adapter from local-model settings."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(
            base_url=settings.local_model_base_url,
            api_key=settings.local_model_api_key,
            model=settings.local_model_name,
            temperature=settings.local_model_temperature,
            max_tokens=settings.local_model_max_tokens,
            timeout=settings.local_model_timeout,
        )
