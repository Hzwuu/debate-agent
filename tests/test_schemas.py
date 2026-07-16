"""Contract tests for API-facing Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from debate_agent.schemas import DebateRequest, DimensionScores, JudgeVerdict


def _score(total_score: int, *, evidence: int = 25) -> DimensionScores:
    """Build a scorecard whose dimensions add up to the requested total."""
    return DimensionScores(
        position_consistency=15,
        logic=25,
        evidence=evidence,
        rebuttal=20,
        clarity=10,
        rule_compliance=total_score - 70 - evidence,
        total_score=total_score,
    )


def test_debate_request_supplies_api_defaults_and_rejects_invalid_rounds() -> None:
    """A request defaults optional API controls and bounds its round count."""
    request = DebateRequest(
        topic="Should cities restrict private cars in dense downtown areas?",
        pro_position="Cities should restrict private cars.",
        con_position="Cities should not restrict private cars.",
    )

    assert request.rounds == 2
    assert request.use_retrieval is True
    assert request.judge_backend == "cloud"

    with pytest.raises(ValidationError):
        DebateRequest(
            topic="A valid topic",
            pro_position="Pro position",
            con_position="Con position",
            rounds=6,
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    (("rounds", "2"), ("use_retrieval", "false")),
)
def test_debate_request_rejects_string_control_values(
    field_name: str, value: str
) -> None:
    """Control fields accept JSON booleans and numbers, not string lookalikes."""
    payload = {
        "topic": "Should cities restrict private cars?",
        "pro_position": "Yes, to reduce congestion.",
        "con_position": "No, because accessibility matters.",
        field_name: value,
    }

    with pytest.raises(ValidationError):
        DebateRequest(**payload)


def test_complete_verdict_accepts_matching_100_and_90_scorecards() -> None:
    """A fully populated verdict accepts scorecards that match their totals."""
    verdict = JudgeVerdict(
        pro_score=_score(100),
        con_score=_score(90, evidence=20),
        winner="pro",
        rationale="The pro side supplied stronger evidence and rebuttals.",
        decisive_points=["The pro side directly addressed the central trade-off."],
        unsupported_claims=[],
        pro_improvements=["Add a local implementation example."],
        con_improvements=["Cite evidence for the alternative policy."],
        citation_audit=[],
    )

    assert verdict.pro_score.total_score == 100
    assert verdict.con_score.total_score == 90
    assert verdict.winner == "pro"


def test_verdict_rejects_dimension_totals_that_do_not_match_side_total() -> None:
    """Each side total must equal the sum of its six dimension scores."""
    with pytest.raises(ValidationError, match="sum"):
        DimensionScores(
            position_consistency=15,
            logic=25,
            evidence=25,
            rebuttal=20,
            clarity=10,
            rule_compliance=5,
            total_score=99,
        )


def test_dimension_scores_reject_boolean_score_values() -> None:
    """Boolean values cannot silently become numeric rubric scores."""
    with pytest.raises(ValidationError):
        DimensionScores(
            position_consistency=True,
            logic=25,
            evidence=25,
            rebuttal=20,
            clarity=10,
            rule_compliance=5,
            total_score=86,
        )


def test_verdict_rejects_draw_when_scores_are_more_than_three_apart() -> None:
    """A draw cannot be declared for materially different side totals."""
    with pytest.raises(ValidationError, match="draw"):
        JudgeVerdict(
            pro_score=_score(100),
            con_score=_score(90, evidence=20),
            winner="draw",
            rationale="The scores are too far apart for a draw.",
        )
