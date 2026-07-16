"""Deterministic no-network backend for local development and tests."""

from __future__ import annotations

import asyncio
import json
import random
from time import perf_counter
from typing import Literal

import httpx

from debate_agent.backends.base import (
    GenerationResult,
    Messages,
    ModelBackend,
    elapsed_milliseconds,
)


MockFailureMode = Literal[
    "none", "legal_json", "illegal_json", "timeout", "empty", "api_error"
]


class MockBackend(ModelBackend):
    """Offline backend with controllable deterministic responses and failures."""

    process_in_flight = 0
    process_max_in_flight = 0

    def __init__(
        self,
        *,
        seed: int = 0,
        failure_mode: MockFailureMode = "none",
        delay_seconds: float = 0.0,
        retry_delay_seconds: float = 0.1,
    ) -> None:
        super().__init__(retry_delay_seconds=retry_delay_seconds)
        self._random = random.Random(seed)
        self.failure_mode = failure_mode
        self.delay_seconds = delay_seconds
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0

    @classmethod
    def reset_process_observability(cls) -> None:
        """Reset test-visible shared-call metrics when no call is active."""
        if cls.process_in_flight:
            raise RuntimeError("cannot reset mock metrics while calls are in flight")
        cls.process_max_in_flight = 0

    async def _generate_once(
        self, messages: Messages, *, json_mode: bool
    ) -> GenerationResult:
        """Return a fake result or the selected no-network failure."""
        del messages
        started_at = perf_counter()
        self.calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        type(self).process_in_flight += 1
        type(self).process_max_in_flight = max(
            type(self).process_max_in_flight,
            type(self).process_in_flight,
        )
        try:
            if self.delay_seconds:
                await asyncio.sleep(self.delay_seconds)

            if self.failure_mode == "timeout":
                raise httpx.ReadTimeout("mock timeout")
            if self.failure_mode == "api_error":
                request = httpx.Request("POST", "https://mock.invalid/chat/completions")
                response = httpx.Response(503, request=request)
                raise httpx.HTTPStatusError(
                    "mock API request failed", request=request, response=response
                )

            if self.failure_mode == "empty":
                text = ""
            elif self.failure_mode == "illegal_json":
                text = "{this is deliberately invalid JSON"
            elif self.failure_mode == "legal_json" or json_mode:
                text = json.dumps(
                    {
                        "argument": "A deterministic mock argument.",
                        "position": self._random.choice(("pro", "con")),
                    },
                    sort_keys=True,
                )
            else:
                text = (
                    "Mock argument "
                    f"{self._random.randint(1, 1_000_000)} supports a clear position."
                )

            return GenerationResult(
                text=text,
                model="mock",
                elapsed_ms=elapsed_milliseconds(started_at),
            )
        finally:
            self.in_flight -= 1
            type(self).process_in_flight -= 1
