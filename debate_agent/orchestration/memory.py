"""In-process structured debate memory with deterministic periodic compression."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from typing import Any


@dataclass(frozen=True, slots=True)
class DebateTurn:
    """Auditable public speech fields used by later speakers and the judge."""

    side: str
    sequence: int
    round_type: str
    content: str
    summary: str
    claims: list[str]
    questions: list[str]
    citations: list[str]


class DebateMemory:
    """Keep raw turns while periodically creating a bounded running summary."""

    def __init__(self, *, summary_every: int = 2, summary_limit: int = 2000) -> None:
        if summary_every < 1 or summary_limit < 1:
            raise ValueError("summary limits must be positive")
        self.summary_every = summary_every
        self.summary_limit = summary_limit
        self.turns: list[DebateTurn] = []
        self.summary = ""

    def add_turn(self, turn: Mapping[str, Any] | Any) -> DebateTurn:
        """Record raw content, claims/questions/citations, then compress every N turns."""
        item = self._normalise(turn)
        self.turns.append(item)
        if len(self.turns) % self.summary_every == 0:
            self._refresh_summary()
        return item

    add_speech = add_turn

    def recent_opponent_turns(self, side: str, *, limit: int = 2) -> list[DebateTurn]:
        """Return only recent opposing public turns in chronological order."""
        selected = [turn for turn in self.turns if turn.side != side]
        return selected[-max(limit, 0) :]

    @staticmethod
    def _normalise(turn: Mapping[str, Any] | Any) -> DebateTurn:
        if isinstance(turn, Mapping):
            data = turn
        else:
            dump = getattr(turn, "model_dump", None)
            data = dump() if callable(dump) else vars(turn)

        def values(name: str) -> list[str]:
            raw = data.get(name, [])
            if not isinstance(raw, list):
                return []
            output: list[str] = []
            for value in raw:
                if isinstance(value, Mapping):
                    value = value.get("text", "")
                if value:
                    output.append(str(value))
            return output

        return DebateTurn(
            side=str(data.get("side", "unknown")),
            sequence=int(data.get("sequence", len(data) + 1)),
            round_type=str(data.get("round_type", "opening")),
            content=str(data.get("content", data.get("public_response", ""))),
            summary=str(data.get("summary", "")),
            claims=values("claims"),
            questions=values("questions"),
            citations=values("citations"),
        )

    def _refresh_summary(self) -> None:
        lines = []
        for turn in self.turns:
            detail = turn.summary or turn.content
            claims = "; ".join(turn.claims[:2])
            questions = "; ".join(turn.questions[:2])
            suffix = "".join(
                part
                for part in (
                    f" 主张：{claims}" if claims else "",
                    f" 问题：{questions}" if questions else "",
                )
            )
            lines.append(f"{turn.side}/{turn.round_type}: {detail}{suffix}")
        self.summary = self._truncate("\n".join(lines), self.summary_limit)

    @staticmethod
    def _truncate(value: str, limit: int) -> str:
        return value if len(value) <= limit else value[: max(0, limit - 1)] + "…"
