"""Con-side debate agent.

The filename avoids the Windows-reserved ``CON`` device name, which cannot be
reliably indexed or checked out by Git on Windows.
"""

from __future__ import annotations

from debate_agent.agents.base import BaseAgent, load_system_prompt
from debate_agent.backends.base import ModelBackend
from debate_agent.exceptions import StructuredOutputError
from debate_agent.schemas import Speech


class ConAgent(BaseAgent[Speech]):
    """Produce validated speeches that consistently oppose the pro position."""

    output_schema = Speech
    side = "con"

    def __init__(self, model_backend: ModelBackend) -> None:
        super().__init__(
            name="con",
            role="Con debate participant",
            system_prompt=load_system_prompt("con_system.md"),
            model_backend=model_backend,
        )

    def validate_output(self, raw: str) -> Speech:
        """Reject otherwise valid Speech objects that switch sides."""
        speech = super().validate_output(raw)
        if speech.side != self.side:
            raise StructuredOutputError("Con agent output must use side 'con'.")
        return speech
