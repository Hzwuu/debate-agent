"""Citation checks keep debate claims tied to the current retrieval context."""

from __future__ import annotations

from debate_agent.retrieval.citation_validator import CitationValidator


def test_citation_validator_accepts_current_identifier_with_keyword_support() -> None:
    """A cited evidence block sharing claim language is a valid citation."""
    result = CitationValidator().validate(
        "拥堵收费减少高峰私家车出行[资料1]",
        [{"id": "资料1", "content": "研究发现拥堵收费减少高峰私家车出行。"}],
    )

    assert result.status == "valid"
    assert result.citation_id == "资料1"


def test_citation_validator_marks_weak_and_unknown_evidence_separately() -> None:
    """Known-but-unrelated support differs from an identifier outside current evidence."""
    validator = CitationValidator()
    evidence = [{"id": "资料1", "content": "公交站点数量在去年增加。"}]

    weak = validator.validate("拥堵收费降低排放[资料1]", evidence)
    unknown = validator.validate("拥堵收费降低排放[资料9]", evidence)

    assert weak.status == "weak_support"
    assert unknown.status == "unverifiable"
