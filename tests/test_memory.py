"""Tests for bounded debate transcript memory and prompt contexts."""

from __future__ import annotations

from debate_agent.orchestration.context_builder import ContextBuilder
from debate_agent.orchestration.memory import DebateMemory


def _turn(side: str, sequence: int, round_type: str = "opening") -> dict[str, object]:
    return {
        "side": side,
        "sequence": sequence,
        "round_type": round_type,
        "content": f"{side} turn {sequence}: " + "论点" * 80,
        "summary": f"{side} summary {sequence}",
        "claims": [{"text": f"{side} claim {sequence}"}],
        "questions": [f"{side} question {sequence}"],
        "citations": ["资料1"],
    }


def test_memory_preserves_structured_turns_and_compresses_every_two_turns() -> None:
    """Raw speeches remain auditable while a running summary bounds future prompts."""
    memory = DebateMemory(summary_every=2)
    memory.add_turn(_turn("pro", 1))
    assert memory.summary == ""
    memory.add_turn(_turn("con", 2))

    assert memory.summary
    assert memory.turns[0].claims == ["pro claim 1"]
    assert memory.turns[1].questions == ["con question 2"]
    assert memory.turns[0].citations == ["资料1"]


def test_context_builder_limits_debater_and_prioritizes_judge_evidence() -> None:
    """Participant prompts exclude irrelevant transcript while judges see key late turns."""
    memory = DebateMemory(summary_every=2)
    memory.add_turn(_turn("pro", 1, "opening"))
    memory.add_turn(_turn("con", 2, "question"))
    memory.add_turn(_turn("pro", 3, "rebuttal"))
    memory.add_turn(_turn("con", 4, "closing"))
    builder = ContextBuilder(max_chars=500, recent_opponent_turns=1)

    debater = builder.build_debater_context(
        topic="是否实施拥堵收费",
        side="pro",
        task="回应反方",
        memory=memory,
        evidence="[资料1] 拥堵收费减少车流。",
        rules="仅使用给出的证据。",
    )
    judge = builder.build_judge_context("是否实施拥堵收费", memory)

    assert len(debater["prompt_context"]) <= 500
    assert "con turn 4" in debater["opponent_turns"]
    assert "pro turn 3" not in debater["opponent_turns"]
    assert judge["transcript"].splitlines()[0].startswith("[closing]")
    assert len(judge["prompt_context"]) <= 500


def test_context_builder_truncates_exposed_transcript_fields() -> None:
    """No context field returned to a caller accidentally carries an unlimited log."""
    memory = DebateMemory()
    for sequence in range(1, 7):
        memory.add_turn(
            {
                **_turn("con" if sequence % 2 else "pro", sequence),
                "content": "材料" * 400,
            }
        )
    builder = ContextBuilder(max_chars=300, recent_opponent_turns=2)

    debater = builder.build_debater_context(
        topic="测试主题",
        side="pro",
        task="测试任务",
        memory=memory,
        evidence="证据" * 400,
        rules="规则" * 100,
    )
    judge = builder.build_judge_context("测试主题", memory)

    assert len(debater["opponent_turns"]) <= 300
    assert len(judge["transcript"]) <= 300
