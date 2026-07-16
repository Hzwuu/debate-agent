"""Build role-specific prompt payloads without exposing an unbounded transcript."""

from __future__ import annotations

from .memory import DebateMemory, DebateTurn


class ContextBuilder:
    """Shape compact participant and judge context from explicit trusted fields."""

    def __init__(
        self, *, max_chars: int = 16_000, recent_opponent_turns: int = 2
    ) -> None:
        if max_chars < 64 or recent_opponent_turns < 0:
            raise ValueError(
                "max_chars must be at least 64 and turn count non-negative"
            )
        self.max_chars = max_chars
        self.recent_opponent_turns = recent_opponent_turns

    def build_debater_context(
        self,
        *,
        topic: str,
        side: str,
        task: str,
        memory: DebateMemory,
        evidence: str = "",
        rules: str = "",
    ) -> dict[str, str]:
        """Give a speaker only its assignment, bounded memory, evidence, and opponent turns."""
        opponent_turns = self._truncate(
            "\n".join(
                self._render_turn(turn)
                for turn in memory.recent_opponent_turns(
                    side, limit=self.recent_opponent_turns
                )
            ),
            self.max_chars,
        )
        sections = [
            ("主题", topic),
            ("立场", side),
            ("任务", task),
            ("规则", rules),
            ("压缩摘要", memory.summary),
            ("对方最近发言", opponent_turns),
            ("证据", evidence),
        ]
        prompt_context = self._compose(sections)
        return {
            "topic": topic,
            "side": side,
            "task": task,
            "summary": memory.summary,
            "opponent_turns": opponent_turns,
            "evidence": evidence,
            "rules": rules,
            "prompt_context": prompt_context,
        }

    def build_judge_context(self, topic: str, memory: DebateMemory) -> dict[str, str]:
        """Prioritise closing, questions, rebuttals, and openings for a bounded verdict prompt."""
        priorities = {
            "closing": 0,
            "question": 1,
            "answer": 1,
            "rebuttal": 2,
            "opening": 3,
        }
        ordered = sorted(
            memory.turns,
            key=lambda turn: (priorities.get(turn.round_type, 4), -turn.sequence),
        )
        transcript = self._truncate(
            "\n".join(self._render_turn(turn) for turn in ordered), self.max_chars
        )
        prompt_context = self._compose(
            [
                ("主题", topic),
                ("压缩摘要", memory.summary),
                ("优先阅览的辩论记录", transcript),
            ]
        )
        return {
            "topic": topic,
            "summary": memory.summary,
            "transcript": transcript,
            "prompt_context": prompt_context,
        }

    def _compose(self, sections: list[tuple[str, str]]) -> str:
        """Retain every required label, safely shortening values to the configured budget."""
        labels = [f"{label}: " for label, _ in sections]
        separators = len(sections) - 1
        available = max(self.max_chars - sum(map(len, labels)) - separators, 0)
        nonempty = [value for _, value in sections if value]
        share = max(1, available // max(len(nonempty), 1))
        rendered = []
        remaining = available
        for index, ((label, value), prefix) in enumerate(
            zip(sections, labels, strict=True)
        ):
            later = sum(1 for _, pending in sections[index + 1 :] if pending)
            allocation = (
                remaining
                if not value
                else max(0, min(len(value), max(share, remaining - later)))
            )
            clipped = self._truncate(value, allocation)
            remaining -= len(clipped)
            rendered.append(prefix + clipped)
        return "\n".join(rendered)[: self.max_chars]

    @staticmethod
    def _render_turn(turn: DebateTurn) -> str:
        return f"[{turn.round_type}] {turn.side} turn {turn.sequence}: {turn.content}"

    @staticmethod
    def _truncate(value: str, limit: int) -> str:
        if len(value) <= limit:
            return value
        if limit <= 0:
            return ""
        return value[: max(0, limit - 1)] + "…"
