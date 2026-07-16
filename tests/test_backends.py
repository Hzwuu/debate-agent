"""Behavioral tests for model backend adapters."""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from debate_agent.backends import (
    AlibabaCloudBackend,
    BackendFactory,
    MockBackend,
    OpenAICompatibleBackend,
)
from debate_agent.config import Settings
from debate_agent.exceptions import EmptyModelResponseError, ModelCallError


MESSAGES = [{"role": "user", "content": "Give one concise argument."}]


@pytest.mark.asyncio
async def test_mock_backend_serializes_concurrent_generations_process_wide() -> None:
    """One shared semaphore keeps simultaneous model calls at one."""
    MockBackend.reset_process_observability()
    first_backend = MockBackend(seed=7, delay_seconds=0.01, retry_delay_seconds=0)
    second_backend = MockBackend(seed=8, delay_seconds=0.01, retry_delay_seconds=0)

    results = await asyncio.gather(
        *(first_backend.generate(MESSAGES) for _ in range(4)),
        *(second_backend.generate(MESSAGES) for _ in range(4)),
    )

    assert len(results) == 8
    assert first_backend.max_in_flight == second_backend.max_in_flight == 1
    assert MockBackend.process_max_in_flight == 1


@pytest.mark.asyncio
async def test_retryable_mock_failure_uses_exactly_three_attempts() -> None:
    """Timeouts make an initial request plus exactly two retries."""
    backend = MockBackend(
        failure_mode="timeout",
        retry_delay_seconds=0,
    )

    with pytest.raises(ModelCallError, match="timed out"):
        await backend.generate(MESSAGES)

    assert backend.calls == 3


@pytest.mark.asyncio
async def test_mock_output_is_deterministic_for_a_seed() -> None:
    """Offline testing gets repeatable content without network access."""
    first = MockBackend(seed=42)
    second = MockBackend(seed=42)

    first_result = await first.generate(MESSAGES)
    second_result = await second.generate(MESSAGES)

    assert first_result.text == second_result.text
    assert first_result.model == "mock"
    assert first_result.elapsed_ms >= 0


@pytest.mark.asyncio
async def test_streaming_is_explicitly_unsupported() -> None:
    """Callers receive a clear error instead of a silently partial stream."""
    with pytest.raises(NotImplementedError, match="streaming"):
        await MockBackend().stream(MESSAGES)


@pytest.mark.asyncio
async def test_mock_failure_modes_include_legal_and_illegal_json() -> None:
    """Mock mode can exercise both structured-output paths deterministically."""
    legal = MockBackend(seed=3, failure_mode="legal_json")
    illegal = MockBackend(seed=3, failure_mode="illegal_json")

    legal_result = await legal.generate(MESSAGES, json_mode=True)
    illegal_result = await illegal.generate(MESSAGES, json_mode=True)

    assert json.loads(legal_result.text)["position"] in {"pro", "con"}
    with pytest.raises(json.JSONDecodeError):
        json.loads(illegal_result.text)


@pytest.mark.asyncio
async def test_mock_empty_and_api_failures_are_retryable_domain_errors() -> None:
    """Empty outputs and API failures do not leak transport-specific exceptions."""
    empty = MockBackend(failure_mode="empty", retry_delay_seconds=0)
    api_error = MockBackend(failure_mode="api_error", retry_delay_seconds=0)

    with pytest.raises(EmptyModelResponseError):
        await empty.generate(MESSAGES)
    with pytest.raises(ModelCallError, match="request failed"):
        await api_error.generate(MESSAGES)

    assert empty.calls == api_error.calls == 3


@pytest.mark.asyncio
async def test_openai_compatible_backend_posts_json_mode_payload() -> None:
    """The compatible adapter uses the chat-completions JSON-object contract."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"winner":"pro"}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenAICompatibleBackend(
        base_url="https://models.example/v1",
        api_key="test-key",
        model="test-model",
        client=client,
        retry_delay_seconds=0,
    )
    try:
        result = await backend.generate(MESSAGES, json_mode=True)
    finally:
        await client.aclose()

    assert captured["url"] == "https://models.example/v1/chat/completions"
    assert captured["body"] == {
        "model": "test-model",
        "messages": MESSAGES,
        "temperature": 0.0,
        "max_tokens": None,
        "response_format": {"type": "json_object"},
    }
    assert result.text == '{"winner":"pro"}'
    assert result.input_tokens == 12
    assert result.output_tokens == 4


@pytest.mark.asyncio
async def test_openai_compatible_maps_malformed_empty_and_network_responses() -> None:
    """Transport details become stable domain errors for the orchestrator."""
    def malformed_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    def empty_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": " "}}]},
        )

    malformed_client = httpx.AsyncClient(transport=httpx.MockTransport(malformed_handler))
    malformed = OpenAICompatibleBackend(
        base_url="https://models.example/v1",
        api_key="test-key",
        model="test-model",
        client=malformed_client,
        retry_delay_seconds=0,
    )
    empty_client = httpx.AsyncClient(transport=httpx.MockTransport(empty_handler))
    empty = OpenAICompatibleBackend(
        base_url="https://models.example/v1",
        api_key="test-key",
        model="test-model",
        client=empty_client,
        retry_delay_seconds=0,
    )
    network_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: (_ for _ in ()).throw(httpx.ConnectError("offline", request=request))
        )
    )
    network = OpenAICompatibleBackend(
        base_url="https://models.example/v1",
        api_key="test-key",
        model="test-model",
        client=network_client,
        retry_delay_seconds=0,
    )
    try:
        with pytest.raises(ModelCallError, match="malformed"):
            await malformed.generate(MESSAGES)
        with pytest.raises(EmptyModelResponseError):
            await empty.generate(MESSAGES)
        with pytest.raises(ModelCallError, match="request failed"):
            await network.generate(MESSAGES)
    finally:
        await malformed_client.aclose()
        await empty_client.aclose()
        await network_client.aclose()


@pytest.mark.asyncio
async def test_openai_compatible_maps_bad_http_status_to_domain_error() -> None:
    """A non-success HTTP status remains a safe model-call error."""
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(503, json={"error": {"message": "busy"}})
        )
    )
    backend = OpenAICompatibleBackend(
        base_url="https://models.example/v1",
        api_key="test-key",
        model="test-model",
        client=client,
        retry_delay_seconds=0,
    )

    try:
        with pytest.raises(ModelCallError, match="request failed"):
            await backend.generate(MESSAGES)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_compatible_maps_invalid_utf8_json_to_domain_error() -> None:
    """Undecodable HTTP success bodies never leak parser implementation errors."""
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                content=b"\xff",
                headers={"content-type": "application/json"},
            )
        )
    )
    backend = OpenAICompatibleBackend(
        base_url="https://models.example/v1",
        api_key="test-key",
        model="test-model",
        client=client,
        retry_delay_seconds=0,
    )

    try:
        with pytest.raises(ModelCallError, match="malformed"):
            await backend.generate(MESSAGES)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_backend_logs_never_include_api_keys(caplog: pytest.LogCaptureFixture) -> None:
    """Retry diagnostics contain no authorization header or credential value."""
    secret = "credential-that-must-not-appear"
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: (_ for _ in ()).throw(
                httpx.ConnectError("offline", request=request)
            )
        )
    )
    backend = OpenAICompatibleBackend(
        base_url="https://models.example/v1",
        api_key=secret,
        model="test-model",
        client=client,
        retry_delay_seconds=0,
    )

    try:
        with caplog.at_level(logging.WARNING, logger="debate_agent.backends"):
            with pytest.raises(ModelCallError):
                await backend.generate(MESSAGES)
    finally:
        await client.aclose()

    assert secret not in caplog.text
    assert "Authorization" not in caplog.text


def test_factory_reuses_local_and_selects_cloud_or_mock_from_settings() -> None:
    """One factory owns its reusable local adapter and honors selected backends."""
    local_settings = Settings(
        _env_file=None,
        model_backend="local",
        judge_backend="local",
    )
    local_factory = BackendFactory(local_settings)

    assert local_factory.model() is local_factory.judge()

    cloud_settings = Settings(
        _env_file=None,
        model_backend="cloud",
        cloud_model_base_url="https://cloud.example/v1",
        cloud_model_api_key="cloud-key",
        cloud_model_name="cloud-model",
    )
    assert isinstance(BackendFactory(cloud_settings).model(), AlibabaCloudBackend)
    assert isinstance(BackendFactory(Settings(_env_file=None)).model(), MockBackend)
