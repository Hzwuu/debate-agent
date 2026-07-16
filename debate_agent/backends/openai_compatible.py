"""Adapter for OpenAI-compatible chat-completions APIs."""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any

import httpx
from pydantic import SecretStr

from debate_agent.backends.base import (
    GenerationResult,
    Messages,
    ModelBackend,
    elapsed_milliseconds,
)
from debate_agent.exceptions import EmptyModelResponseError, ModelCallError


class OpenAICompatibleBackend(ModelBackend):
    """Call a chat-completions endpoint without provider-specific dependencies."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: SecretStr | str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout: float = 120.0,
        client: httpx.AsyncClient | None = None,
        retry_delay_seconds: float = 0.1,
    ) -> None:
        super().__init__(retry_delay_seconds=retry_delay_seconds)
        normalized_url = base_url.rstrip("/")
        self.chat_completions_url = (
            normalized_url
            if normalized_url.endswith("/chat/completions")
            else f"{normalized_url}/chat/completions"
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._api_key = (
            api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
        )
        self._client = client or httpx.AsyncClient()
        self._owns_client = client is None

    async def aclose(self) -> None:
        """Close an internally owned HTTP client when the application stops."""
        if self._owns_client:
            await self._client.aclose()

    async def _generate_once(
        self, messages: Messages, *, json_mode: bool
    ) -> GenerationResult:
        """Make one validated chat-completions request."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        started_at = perf_counter()
        response = await self._client.post(
            self.chat_completions_url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        try:
            response_payload = response.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ModelCallError("model response was malformed") from error

        if not isinstance(response_payload, dict):
            raise ModelCallError("model response was malformed")
        choices = response_payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ModelCallError("model response was malformed")
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise ModelCallError("model response was malformed")
        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise ModelCallError("model response was malformed")
        content = message.get("content")
        if not isinstance(content, str):
            raise ModelCallError("model response was malformed")
        if not content.strip():
            raise EmptyModelResponseError("model returned an empty response")

        usage = response_payload.get("usage")
        input_tokens = _token_count(usage, "prompt_tokens")
        output_tokens = _token_count(usage, "completion_tokens")
        return GenerationResult(
            text=content,
            model=self.model,
            elapsed_ms=elapsed_milliseconds(started_at),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


def _token_count(usage: object, field_name: str) -> int | None:
    """Read an optional, non-boolean token count from a provider response."""
    if not isinstance(usage, dict):
        return None
    count = usage.get(field_name)
    return count if isinstance(count, int) and not isinstance(count, bool) else None
