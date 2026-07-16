"""Common contracts and safety controls for model backends."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import httpx

from debate_agent.exceptions import EmptyModelResponseError, ModelCallError


logger = logging.getLogger(__name__)

Message = Mapping[str, Any]
Messages = Sequence[Message]
MAX_GENERATION_ATTEMPTS = 3
_PROCESS_MODEL_SEMAPHORE = asyncio.Semaphore(1)


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """The normalized result returned by every model backend."""

    text: str
    model: str
    elapsed_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None


class ModelBackend(ABC):
    """Async model interface with process-wide request serialization and retries."""

    def __init__(self, *, retry_delay_seconds: float = 0.1) -> None:
        self.retry_delay_seconds = retry_delay_seconds

    async def generate(
        self, messages: Messages, *, json_mode: bool = False
    ) -> GenerationResult:
        """Generate a response after safely retrying transient model failures."""
        async with _PROCESS_MODEL_SEMAPHORE:
            return await self._generate_with_retries(messages, json_mode=json_mode)

    async def stream(self, messages: Messages, *, json_mode: bool = False) -> None:
        """Reject streaming until a complete, compatible stream contract exists."""
        del messages, json_mode
        raise NotImplementedError("Model backend streaming is not implemented.")

    async def _generate_with_retries(
        self, messages: Messages, *, json_mode: bool
    ) -> GenerationResult:
        for attempt in range(MAX_GENERATION_ATTEMPTS):
            try:
                result = await self._generate_once(messages, json_mode=json_mode)
                if not result.text.strip():
                    raise EmptyModelResponseError("model returned an empty response")
                return result
            except EmptyModelResponseError as error:
                retry_error: ModelCallError = error
            except (asyncio.TimeoutError, httpx.TimeoutException):
                retry_error = ModelCallError("model request timed out")
            except httpx.HTTPError:
                retry_error = ModelCallError("model request failed")

            if attempt == MAX_GENERATION_ATTEMPTS - 1:
                raise retry_error

            logger.warning(
                "Model request attempt %d failed (%s); retrying.",
                attempt + 1,
                type(retry_error).__name__,
            )
            await asyncio.sleep(self.retry_delay_seconds * (2**attempt))

        raise AssertionError("unreachable retry state")

    @abstractmethod
    async def _generate_once(
        self, messages: Messages, *, json_mode: bool
    ) -> GenerationResult:
        """Perform one backend-specific generation attempt."""


def elapsed_milliseconds(started_at: float) -> int:
    """Return elapsed monotonic time in integer milliseconds."""
    return int((perf_counter() - started_at) * 1000)
