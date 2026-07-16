"""Lightweight checks for citations against the exact evidence supplied to a turn."""

from __future__ import annotations

from dataclasses import dataclass
import re
from collections.abc import Mapping, Sequence

from .embeddings import keyword_tokens


@dataclass(frozen=True, slots=True)
class CitationValidation:
    """The verdict for one claim/citation pair."""

    citation_id: str | None
    status: str
    matched_keywords: tuple[str, ...] = ()
    notes: str = ""


_CITATION = re.compile(r"(?:\[|【|\()?\s*(资料\d+)\s*(?:\]|】|\))?")


class CitationValidator:
    """Require citation IDs to be current and evidence text to share claim keywords."""

    def validate(
        self, claim: str, evidence: Sequence[Mapping[str, object]]
    ) -> CitationValidation:
        """Classify a citation as valid, weakly supported, or unverifiable."""
        match = _CITATION.search(claim)
        citation_id = match.group(1) if match else None
        by_id = {
            str(item.get("id", "")): str(item.get("content", "")) for item in evidence
        }
        if not citation_id or citation_id not in by_id:
            return CitationValidation(
                citation_id=citation_id,
                status="unverifiable",
                notes="Citation is absent from the current evidence context.",
            )
        claim_without_citation = _CITATION.sub("", claim)
        claim_terms = {
            token
            for token in keyword_tokens(claim_without_citation)
            if len(token) > 1 or token.isascii()
        }
        evidence_terms = set(keyword_tokens(by_id[citation_id]))
        matched = tuple(sorted(claim_terms & evidence_terms))
        if matched:
            return CitationValidation(citation_id, "valid", matched)
        return CitationValidation(
            citation_id=citation_id,
            status="weak_support",
            notes="The cited evidence is current but does not share claim keywords.",
        )

    def validate_many(
        self, claims: Sequence[str], evidence: Sequence[Mapping[str, object]]
    ) -> list[CitationValidation]:
        """Validate each claim independently against one immutable evidence snapshot."""
        return [self.validate(claim, evidence) for claim in claims]
