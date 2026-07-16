"""Pro-side debate agent."""

from __future__ import annotations

from debate_agent.agents.base import BaseAgent, load_system_prompt
from debate_agent.backends.base import ModelBackend
from debate_agent.exceptions import StructuredOutputError
from debate_agent.schemas import Speech


class ProAgent(BaseAgent[Speech]):
    """Produce validated speeches that consistently support the pro position."""

    output_schema = Speech
    side = "pro"

    def __init__(self, model_backend: ModelBackend) -> None:
        super().__init__(
            name="pro",
            role="Pro debate participant",
            system_prompt=load_system_prompt("pro_system.md"),
            model_backend=model_backend,
        )

    def validate_output(self, raw: str) -> Speech:
        """Reject otherwise valid Speech objects that switch sides."""
        speech = super().validate_output(raw)
        if speech.side != self.side:
            raise StructuredOutputError("Pro agent output must use side 'pro'.")
        return speech
