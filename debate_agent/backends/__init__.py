"""Model backend implementations and the application backend factory."""

from __future__ import annotations

from typing import Literal

from debate_agent.backends.alibaba_cloud import AlibabaCloudBackend
from debate_agent.backends.base import GenerationResult, ModelBackend
from debate_agent.backends.local import LocalBackend
from debate_agent.backends.mock import MockBackend
from debate_agent.backends.openai_compatible import OpenAICompatibleBackend
from debate_agent.config import Settings


BackendName = Literal["mock", "local", "cloud"]


class BackendFactory:
    """Build backends lazily while sharing each configured local adapter."""

    def __init__(self, settings: Settings, *, mock_seed: int = 0) -> None:
        self.settings = settings
        self._mock_backend = MockBackend(seed=mock_seed)
        self._local_backend: LocalBackend | None = None
        self._cloud_backend: AlibabaCloudBackend | None = None

    def build(self, backend_name: BackendName) -> ModelBackend:
        """Return the requested backend, constructing it only on first use."""
        if backend_name == "mock":
            return self._mock_backend
        if backend_name == "local":
            if self._local_backend is None:
                self._local_backend = LocalBackend(self.settings)
            return self._local_backend
        if self._cloud_backend is None:
            self._cloud_backend = AlibabaCloudBackend(self.settings)
        return self._cloud_backend

    def model(self) -> ModelBackend:
        """Return the backend selected for debate participants."""
        return self.build(self.settings.model_backend)

    def judge(self) -> ModelBackend:
        """Return the effective backend selected for judging."""
        return self.build(self.settings.effective_judge_backend)


def create_model_backend(settings: Settings, *, mock_seed: int = 0) -> ModelBackend:
    """Create the backend selected for model calls from application settings."""
    return BackendFactory(settings, mock_seed=mock_seed).model()


__all__ = [
    "AlibabaCloudBackend",
    "BackendFactory",
    "GenerationResult",
    "LocalBackend",
    "MockBackend",
    "ModelBackend",
    "OpenAICompatibleBackend",
    "create_model_backend",
]
