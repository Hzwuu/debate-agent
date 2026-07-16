"""Neutral judge agent."""

from __future__ import annotations

from debate_agent.agents.base import BaseAgent, load_system_prompt
from debate_agent.backends.base import ModelBackend
from debate_agent.schemas import JudgeVerdict


class JudgeAgent(BaseAgent[JudgeVerdict]):
    """Produce a rubric-valid, neutral debate verdict."""

    output_schema = JudgeVerdict

    def __init__(self, model_backend: ModelBackend) -> None:
        super().__init__(
            name="judge",
            role="Neutral debate judge",
            system_prompt=load_system_prompt("judge_system.md"),
            model_backend=model_backend,
        )
