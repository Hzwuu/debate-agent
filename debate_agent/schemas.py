"""Strict Pydantic contracts shared by the debate API and orchestration code."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator


NonEmptyText = Annotated[str, Field(min_length=1)]
TopicText = Annotated[str, Field(min_length=3, max_length=500)]
Score = Annotated[StrictInt, Field(ge=0, le=100)]


class ApiSchema(BaseModel):
    """Base API schema that rejects unexpected fields and trims user text."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DebateRequest(ApiSchema):
    """Validated request used to start a debate."""

    topic: TopicText
    pro_position: NonEmptyText
    con_position: NonEmptyText
    rounds: StrictInt = Field(default=2, ge=1, le=5)
    use_retrieval: StrictBool = True
    judge_backend: Literal["local", "cloud"] = "cloud"


class Claim(ApiSchema):
    """One explicit claim made by a debate participant."""

    text: NonEmptyText
    claim_type: Literal["fact", "inference", "value"]
    supporting_evidence: list[NonEmptyText] = Field(default_factory=list)


class Speech(ApiSchema):
    """A public, structured turn in a debate transcript."""

    round_number: StrictInt = Field(ge=1)
    round_type: Literal["opening", "rebuttal", "question", "answer", "closing"]
    side: Literal["pro", "con"]
    content: NonEmptyText
    summary: NonEmptyText
    claims: list[Claim] = Field(default_factory=list)
    questions: list[NonEmptyText] = Field(default_factory=list)
    concessions: list[NonEmptyText] = Field(default_factory=list)
    unresolved_issues: list[NonEmptyText] = Field(default_factory=list)
    public_response: NonEmptyText
    structured_output_failed: StrictBool = False


class TopicAnalysis(ApiSchema):
    """Neutral framing prepared before debate turns begin."""

    topic: TopicText
    pro_arguments: list[NonEmptyText] = Field(default_factory=list)
    con_arguments: list[NonEmptyText] = Field(default_factory=list)
    key_questions: list[NonEmptyText] = Field(default_factory=list)
    shared_definitions: dict[str, NonEmptyText] = Field(default_factory=dict)


class DimensionScores(ApiSchema):
    """The six rubric dimensions and their validated total for one side."""

    position_consistency: StrictInt = Field(ge=0, le=15)
    logic: StrictInt = Field(ge=0, le=25)
    evidence: StrictInt = Field(ge=0, le=25)
    rebuttal: StrictInt = Field(ge=0, le=20)
    clarity: StrictInt = Field(ge=0, le=10)
    rule_compliance: StrictInt = Field(ge=0, le=5)
    total_score: Score

    @model_validator(mode="after")
    def total_matches_dimensions(self) -> "DimensionScores":
        """Require the declared total to equal all six rubric dimensions."""
        dimension_sum = (
            self.position_consistency
            + self.logic
            + self.evidence
            + self.rebuttal
            + self.clarity
            + self.rule_compliance
        )
        if dimension_sum != self.total_score:
            raise ValueError(
                "The six dimension scores must sum to the side total_score."
            )
        return self


class CitationAuditItem(ApiSchema):
    """Assessment of whether one cited source supports a claim."""

    claim: NonEmptyText
    citation_id: str | None = None
    status: Literal["supported", "unsupported", "unverifiable"]
    notes: str = ""


class JudgeVerdict(ApiSchema):
    """Final judge evaluation, scores, and improvement guidance."""

    pro_score: DimensionScores
    con_score: DimensionScores
    winner: Literal["pro", "con", "draw"]
    rationale: NonEmptyText
    decisive_points: list[NonEmptyText] = Field(default_factory=list)
    unsupported_claims: list[NonEmptyText] = Field(default_factory=list)
    pro_improvements: list[NonEmptyText] = Field(default_factory=list)
    con_improvements: list[NonEmptyText] = Field(default_factory=list)
    citation_audit: list[CitationAuditItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def winner_matches_scores(self) -> "JudgeVerdict":
        """Validate the winner against the two scorecard totals."""
        pro_total = self.pro_score.total_score
        con_total = self.con_score.total_score
        difference = abs(pro_total - con_total)

        if self.winner == "draw":
            if difference > 3:
                raise ValueError("A draw requires side totals within three points.")
        elif self.winner == "pro" and pro_total <= con_total:
            raise ValueError("The pro side can win only with a higher total_score.")
        elif self.winner == "con" and con_total <= pro_total:
            raise ValueError("The con side can win only with a higher total_score.")
        return self


class DocumentResponse(ApiSchema):
    """Metadata for one uploaded document."""

    document_id: NonEmptyText
    filename: NonEmptyText
    content_type: NonEmptyText
    size_bytes: StrictInt = Field(ge=0)
    page_count: StrictInt = Field(ge=0)
    created_at: datetime


class DocumentsResponse(ApiSchema):
    """Paginated-free response containing all available document metadata."""

    documents: list[DocumentResponse] = Field(default_factory=list)


class DebateSummary(ApiSchema):
    """Compact state returned when listing debates."""

    debate_id: NonEmptyText
    topic: TopicText
    status: Literal["pending", "running", "completed", "interrupted", "failed"]
    rounds: StrictInt = Field(ge=1, le=5)
    created_at: datetime
    updated_at: datetime
    winner: Literal["pro", "con", "draw"] | None = None


class DebateResponse(ApiSchema):
    """Full debate result including transcript and optional verdict."""

    debate: DebateSummary
    transcript: list[Speech] = Field(default_factory=list)
    verdict: JudgeVerdict | None = None


class TranscriptResponse(ApiSchema):
    """Transcript-only response for a single debate."""

    debate_id: NonEmptyText
    transcript: list[Speech] = Field(default_factory=list)


class HealthResponse(ApiSchema):
    """Health status exposed by the service health endpoint."""

    status: Literal["ok"] = "ok"
    version: NonEmptyText
    database_available: StrictBool
    api_available: StrictBool = True
    fts_available: StrictBool = False
    vector_available: StrictBool = False
    model_configured: StrictBool = False


class DeleteResponse(ApiSchema):
    """Confirmation returned after a document has been removed."""

    deleted: StrictBool
