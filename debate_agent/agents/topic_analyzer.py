"""Neutral topic analysis agent."""

from __future__ import annotations

from debate_agent.agents.base import BaseAgent, load_system_prompt
from debate_agent.backends.base import ModelBackend
from debate_agent.schemas import TopicAnalysis


class TopicAnalyzerAgent(BaseAgent[TopicAnalysis]):
    """Produce validated neutral framing before a debate starts."""

    output_schema = TopicAnalysis

    def __init__(self, model_backend: ModelBackend) -> None:
        super().__init__(
            name="topic_analyzer",
            role="Neutral topic analyzer",
            system_prompt=load_system_prompt("topic_analyzer_system.md"),
            model_backend=model_backend,
        )
