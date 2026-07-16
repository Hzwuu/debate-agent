"""The explicit, restartable sequence of a single debate."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class DebateStage(StrEnum):
    """Stable persisted names for every kind of debate action."""

    TOPIC_ANALYSIS = "topic_analysis"
    PRO_OPENING = "pro_opening"
    CON_OPENING = "con_opening"
    PRO_REBUTTAL = "pro_rebuttal"
    CON_REBUTTAL = "con_rebuttal"
    PRO_QUESTION = "pro_question"
    CON_ANSWER = "con_answer"
    CON_QUESTION = "con_question"
    PRO_ANSWER = "pro_answer"
    PRO_CLOSING = "pro_closing"
    CON_CLOSING = "con_closing"
    JUDGMENT = "judgment"


@dataclass(frozen=True, slots=True)
class StageSpec:
    """One occurrence in the deterministic stage plan."""

    sequence: int
    stage: DebateStage
    side: str | None = None
    round_number: int | None = None

    @property
    def is_speech(self) -> bool:
        """Whether this stage generates a public transcript turn."""
        return self.side is not None

    @property
    def round_type(self) -> str | None:
        """Map persisted stage kinds to the public speech schema vocabulary."""
        if "opening" in self.stage.value:
            return "opening"
        if "rebuttal" in self.stage.value:
            return "rebuttal"
        if "question" in self.stage.value:
            return "question"
        if "answer" in self.stage.value:
            return "answer"
        if "closing" in self.stage.value:
            return "closing"
        return None

    @property
    def task(self) -> str:
        """Provide a compact role instruction without trusting transcript content."""
        tasks = {
            DebateStage.PRO_OPENING: "Present the affirmative opening case.",
            DebateStage.CON_OPENING: "Present the negative opening case.",
            DebateStage.PRO_REBUTTAL: "Rebut the opposing case directly.",
            DebateStage.CON_REBUTTAL: "Rebut the opposing case directly.",
            DebateStage.PRO_QUESTION: "Ask one focused cross-examination question.",
            DebateStage.CON_ANSWER: "Answer the preceding cross-examination question.",
            DebateStage.CON_QUESTION: "Ask one focused cross-examination question.",
            DebateStage.PRO_ANSWER: "Answer the preceding cross-examination question.",
            DebateStage.PRO_CLOSING: "Give a concise affirmative closing statement.",
            DebateStage.CON_CLOSING: "Give a concise negative closing statement.",
        }
        return tasks.get(self.stage, "Perform the assigned debate action.")


def build_stage_plan(rounds: int) -> list[StageSpec]:
    """Create openings, requested paired rebuttals, and exactly two cross-exams."""
    if rounds < 1:
        raise ValueError("rounds must be at least one")

    items: list[tuple[DebateStage, str | None, int | None]] = [
        (DebateStage.TOPIC_ANALYSIS, None, None),
        (DebateStage.PRO_OPENING, "pro", 1),
        (DebateStage.CON_OPENING, "con", 1),
    ]
    for round_number in range(1, rounds + 1):
        items.extend(
            [
                (DebateStage.PRO_REBUTTAL, "pro", round_number),
                (DebateStage.CON_REBUTTAL, "con", round_number),
            ]
        )
    for cycle in range(1, 3):
        items.extend(
            [
                (DebateStage.PRO_QUESTION, "pro", cycle),
                (DebateStage.CON_ANSWER, "con", cycle),
                (DebateStage.CON_QUESTION, "con", cycle),
                (DebateStage.PRO_ANSWER, "pro", cycle),
            ]
        )
    items.extend(
        [
            (DebateStage.PRO_CLOSING, "pro", rounds + 1),
            (DebateStage.CON_CLOSING, "con", rounds + 1),
            (DebateStage.JUDGMENT, None, None),
        ]
    )
    return [
        StageSpec(sequence=index, stage=stage, side=side, round_number=round_number)
        for index, (stage, side, round_number) in enumerate(items, 1)
    ]
