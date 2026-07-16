"""Pydantic-only use cases for creating, running, and reading debates."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from debate_agent.exceptions import DebateNotFoundError
from debate_agent.orchestration.debate import StageObserver
from debate_agent.schemas import (
    DebateRequest,
    DebateResponse,
    DebateSummary,
    JudgeVerdict,
    Speech,
    TranscriptResponse,
)

if TYPE_CHECKING:
    from debate_agent.services import AppContainer


class DebateService:
    """Translate storage records into the public schema boundary."""

    def __init__(self, container: "AppContainer") -> None:
        self.container = container

    async def create(self, request: DebateRequest) -> DebateResponse:
        """Persist a validated request without starting model execution."""
        debate = self.container.repository.create_debate(
            topic=request.topic,
            pro_position=request.pro_position,
            con_position=request.con_position,
            rounds=request.rounds,
            use_retrieval=request.use_retrieval,
            judge_backend=request.judge_backend,
        )
        return self._response(debate.id)

    async def run(
        self,
        debate_id: str,
        *,
        stage_observer: StageObserver | None = None,
    ) -> DebateResponse:
        """Run or resume a persisted debate and return its public result."""
        result = await self.container.orchestrator.run(
            debate_id,
            stage_observer=stage_observer,
        )
        return self._response(result.debate.id)

    async def create_and_run(
        self,
        request: DebateRequest,
        *,
        stage_observer: StageObserver | None = None,
    ) -> DebateResponse:
        """Convenience operation for the synchronous CLI path."""
        created = await self.create(request)
        return await self.run(created.debate.debate_id, stage_observer=stage_observer)

    async def get(self, debate_id: str) -> DebateResponse:
        """Return one persisted debate, whether pending or complete."""
        return self._response(debate_id)

    async def transcript(self, debate_id: str) -> TranscriptResponse:
        """Return only the ordered public transcript for a debate."""
        debate = self.container.repository.get_debate(debate_id)
        if debate is None:
            raise DebateNotFoundError(f"Unknown debate: {debate_id}")
        return TranscriptResponse(
            debate_id=debate.id,
            transcript=[
                self._speech_schema(item)
                for item in self.container.repository.list_speeches(debate.id)
            ],
        )

    def _response(self, debate_id: str) -> DebateResponse:
        debate = self.container.repository.get_debate(debate_id)
        if debate is None:
            raise DebateNotFoundError(f"Unknown debate: {debate_id}")
        stored_verdict = self.container.repository.get_verdict(debate.id)
        verdict = (
            JudgeVerdict.model_validate(stored_verdict.verdict_payload)
            if stored_verdict is not None
            else None
        )
        return DebateResponse(
            debate=DebateSummary(
                debate_id=debate.id,
                topic=debate.topic,
                status=debate.status,
                rounds=debate.rounds,
                created_at=debate.created_at,
                updated_at=debate.updated_at,
                winner=verdict.winner if verdict is not None else None,
            ),
            transcript=[
                self._speech_schema(item)
                for item in self.container.repository.list_speeches(debate.id)
            ],
            verdict=verdict,
        )

    @staticmethod
    def _speech_schema(item: Any) -> Speech:
        return Speech.model_validate(
            {
                "round_number": item.round_number,
                "round_type": item.round_type,
                "side": item.side,
                "content": item.content,
                "summary": item.summary,
                "claims": item.claims,
                "questions": item.questions,
                "concessions": item.concessions,
                "unresolved_issues": item.unresolved_issues,
                "public_response": item.public_response,
                "structured_output_failed": item.structured_output_failed,
            }
        )
