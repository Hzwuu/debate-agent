"""Synchronous repository methods used by higher-level asynchronous services."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session

from .database import Database
from .models import (
    Chunk,
    Debate,
    Document,
    JudgeResult,
    ModelCall,
    RetrievalSnapshot,
    Speech,
    Stage,
    utc_now,
)


class DebateRepository:
    """Persist and retrieve debate records through explicit transactions."""

    def __init__(self, database: Database) -> None:
        self.database = database

    @contextmanager
    def _write_session(self, session: Session | None = None) -> Iterator[Session]:
        """Use a caller-owned transaction or create one for a single write."""
        if session is not None:
            yield session
        else:
            with self.database.transaction() as managed_session:
                yield managed_session

    def create_debate(
        self,
        *,
        topic: str,
        pro_position: str,
        con_position: str,
        rounds: int,
        use_retrieval: bool,
        judge_backend: str,
        session: Session | None = None,
    ) -> Debate:
        """Store a newly configured debate in the pending state."""
        debate = Debate(
            topic=topic,
            pro_position=pro_position,
            con_position=con_position,
            rounds=rounds,
            use_retrieval=use_retrieval,
            judge_backend=judge_backend,
        )
        with self._write_session(session) as write_session:
            write_session.add(debate)
            write_session.flush()
        return debate

    def get_debate(self, debate_id: str) -> Debate | None:
        """Return one debate, if present."""
        with self.database.session_factory() as session:
            return session.scalar(select(Debate).where(Debate.id == debate_id))

    def set_debate_status(
        self,
        debate_id: str,
        status: str,
        *,
        session: Session | None = None,
    ) -> Debate:
        """Persist a lifecycle transition without exposing ORM mutation to callers."""
        with self._write_session(session) as write_session:
            debate = write_session.get(Debate, debate_id)
            if debate is None:
                raise KeyError(f"Unknown debate: {debate_id}")
            debate.status = status
            debate.updated_at = utc_now()
            write_session.flush()
        return debate

    def record_stage_started(
        self,
        debate_id: str,
        *,
        stage_type: str,
        sequence: int,
        side: str | None = None,
        round_number: int | None = None,
        input_payload: dict[str, object] | None = None,
        session: Session | None = None,
    ) -> Stage:
        """Create a running stage before the orchestrator executes its work."""
        stage = Stage(
            debate_id=debate_id,
            stage_type=stage_type,
            sequence=sequence,
            side=side,
            round_number=round_number,
            status="running",
            input_payload=input_payload,
            started_at=utc_now(),
        )
        with self._write_session(session) as write_session:
            write_session.add(stage)
            write_session.flush()
        return stage

    def record_stage_finished(
        self,
        stage_id: str,
        *,
        status: str = "completed",
        error: str | None = None,
        output_payload: dict[str, object] | None = None,
        session: Session | None = None,
    ) -> Stage:
        """Finish a stage and retain its result or terminal error."""
        with self._write_session(session) as write_session:
            stage = write_session.get(Stage, stage_id)
            if stage is None:
                raise KeyError(f"Unknown stage: {stage_id}")
            stage.status = status
            stage.error = error
            stage.output_payload = output_payload
            stage.finished_at = utc_now()
            write_session.flush()
        return stage

    def get_stage(self, stage_id: str) -> Stage | None:
        """Return one stage, if present."""
        with self.database.session_factory() as session:
            return session.get(Stage, stage_id)

    def list_stages(self, debate_id: str) -> list[Stage]:
        """Return debate stages in their configured execution order."""
        statement = (
            select(Stage)
            .where(Stage.debate_id == debate_id)
            .order_by(Stage.sequence, Stage.created_at, Stage.id)
        )
        with self.database.session_factory() as session:
            return list(session.scalars(statement))

    def add_speech(
        self,
        debate_id: str,
        *,
        sequence: int,
        round_number: int,
        round_type: str,
        side: str,
        content: str,
        summary: str,
        public_response: str,
        stage_id: str | None = None,
        claims: list[object] | None = None,
        questions: list[str] | None = None,
        concessions: list[str] | None = None,
        unresolved_issues: list[str] | None = None,
        structured_output_failed: bool = False,
        session: Session | None = None,
    ) -> Speech:
        """Append a structured transcript turn for a debate."""
        speech = Speech(
            debate_id=debate_id,
            stage_id=stage_id,
            sequence=sequence,
            round_number=round_number,
            round_type=round_type,
            side=side,
            content=content,
            summary=summary,
            claims=claims or [],
            questions=questions or [],
            concessions=concessions or [],
            unresolved_issues=unresolved_issues or [],
            public_response=public_response,
            structured_output_failed=structured_output_failed,
        )
        with self._write_session(session) as write_session:
            write_session.add(speech)
            write_session.flush()
        return speech

    def list_speeches(self, debate_id: str) -> list[Speech]:
        """Return the transcript in its explicit, stable sequence order."""
        statement = (
            select(Speech)
            .where(Speech.debate_id == debate_id)
            .order_by(Speech.sequence, Speech.created_at, Speech.id)
        )
        with self.database.session_factory() as session:
            return list(session.scalars(statement))

    def create_document(
        self,
        *,
        filename: str,
        content_type: str,
        size_bytes: int,
        page_count: int,
        source_text: str = "",
        status: str = "ready",
        session: Session | None = None,
    ) -> Document:
        """Store metadata and extracted text for one document."""
        document = Document(
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
            page_count=page_count,
            source_text=source_text,
            status=status,
        )
        with self._write_session(session) as write_session:
            write_session.add(document)
            write_session.flush()
        return document

    def replace_chunks(
        self,
        document_id: str,
        chunks: Sequence[Mapping[str, Any]],
        *,
        session: Session | None = None,
    ) -> list[Chunk]:
        """Atomically replace a document's chunks and FTS5 entries."""
        stored_chunks = [
            Chunk(
                document_id=document_id,
                ordinal=ordinal,
                content=str(chunk["content"]),
                page_number=(
                    int(chunk["page_number"])
                    if chunk.get("page_number") is not None
                    else None
                ),
                metadata_json=dict(
                    chunk.get("metadata", chunk.get("metadata_json", {}))
                ),
            )
            for ordinal, chunk in enumerate(chunks)
        ]
        with self._write_session(session) as write_session:
            if write_session.get(Document, document_id) is None:
                raise KeyError(f"Unknown document: {document_id}")
            write_session.execute(
                text("DELETE FROM chunk_fts WHERE document_id = :document_id"),
                {"document_id": document_id},
            )
            write_session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            write_session.add_all(stored_chunks)
            write_session.flush()
            if stored_chunks:
                write_session.execute(
                    text(
                        "INSERT INTO chunk_fts (chunk_id, document_id, content) "
                        "VALUES (:chunk_id, :document_id, :content)"
                    ),
                    [
                        {
                            "chunk_id": chunk.id,
                            "document_id": document_id,
                            "content": chunk.content,
                        }
                        for chunk in stored_chunks
                    ],
                )
        return stored_chunks

    def list_documents(self) -> list[Document]:
        """Return all documents in stable upload order."""
        statement = select(Document).order_by(Document.created_at, Document.id)
        with self.database.session_factory() as session:
            return list(session.scalars(statement))

    def list_chunks(self, document_id: str) -> list[Chunk]:
        """Return chunks for one document in their source order."""
        statement = (
            select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.ordinal)
        )
        with self.database.session_factory() as session:
            return list(session.scalars(statement))

    def delete_document(
        self, document_id: str, *, session: Session | None = None
    ) -> bool:
        """Atomically remove a document, its chunks, and its FTS5 rows."""
        with self._write_session(session) as write_session:
            document = write_session.get(Document, document_id)
            if document is None:
                return False
            write_session.execute(
                text("DELETE FROM chunk_fts WHERE document_id = :document_id"),
                {"document_id": document_id},
            )
            write_session.delete(document)
        return True

    def record_model_call(
        self,
        debate_id: str,
        *,
        backend: str,
        model_name: str,
        purpose: str,
        status: str = "completed",
        stage_id: str | None = None,
        request_payload: dict[str, Any] | None = None,
        response_payload: dict[str, Any] | None = None,
        error: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        latency_ms: int | None = None,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
        session: Session | None = None,
    ) -> ModelCall:
        """Save the audit record for one completed or failed model call."""
        model_call = ModelCall(
            debate_id=debate_id,
            stage_id=stage_id,
            backend=backend,
            model_name=model_name,
            purpose=purpose,
            status=status,
            request_payload=request_payload,
            response_payload=response_payload,
            error=error,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            started_at=started_at or utc_now(),
            finished_at=finished_at
            or (utc_now() if status in {"completed", "failed"} else None),
        )
        with self._write_session(session) as write_session:
            write_session.add(model_call)
            write_session.flush()
        return model_call

    def list_model_calls(self, debate_id: str) -> list[ModelCall]:
        """Return model audit entries in invocation order."""
        statement = (
            select(ModelCall)
            .where(ModelCall.debate_id == debate_id)
            .order_by(ModelCall.started_at, ModelCall.id)
        )
        with self.database.session_factory() as session:
            return list(session.scalars(statement))

    def save_verdict(
        self,
        debate_id: str,
        verdict: Mapping[str, Any] | Any,
        *,
        session: Session | None = None,
    ) -> JudgeResult:
        """Insert or replace a debate's final judge result atomically."""
        payload = _as_json_mapping(verdict)
        try:
            winner = str(payload["winner"])
            rationale = str(payload["rationale"])
        except KeyError as error:
            raise ValueError(f"Verdict payload is missing {error.args[0]!r}.") from error

        with self._write_session(session) as write_session:
            result = write_session.scalar(
                select(JudgeResult).where(JudgeResult.debate_id == debate_id)
            )
            if result is None:
                result = JudgeResult(
                    debate_id=debate_id,
                    winner=winner,
                    rationale=rationale,
                    pro_score=_optional_mapping(payload.get("pro_score")),
                    con_score=_optional_mapping(payload.get("con_score")),
                    verdict_payload=payload,
                )
                write_session.add(result)
            else:
                result.winner = winner
                result.rationale = rationale
                result.pro_score = _optional_mapping(payload.get("pro_score"))
                result.con_score = _optional_mapping(payload.get("con_score"))
                result.verdict_payload = payload
            write_session.flush()
        return result

    def get_verdict(self, debate_id: str) -> JudgeResult | None:
        """Return the final judge result, if one has been saved."""
        with self.database.session_factory() as session:
            return session.scalar(
                select(JudgeResult).where(JudgeResult.debate_id == debate_id)
            )

    def save_retrieval_snapshot(
        self,
        debate_id: str,
        *,
        query: str,
        results: list[dict[str, Any]],
        context: str,
        stage_id: str | None = None,
        session: Session | None = None,
    ) -> RetrievalSnapshot:
        """Save the evidence context used to produce one stage output."""
        snapshot = RetrievalSnapshot(
            debate_id=debate_id,
            stage_id=stage_id,
            query=query,
            results=results,
            context=context,
        )
        with self._write_session(session) as write_session:
            write_session.add(snapshot)
            write_session.flush()
        return snapshot

    def list_retrieval_snapshots(self, debate_id: str) -> list[RetrievalSnapshot]:
        """Return retrieval audit snapshots in capture order."""
        statement = (
            select(RetrievalSnapshot)
            .where(RetrievalSnapshot.debate_id == debate_id)
            .order_by(RetrievalSnapshot.created_at, RetrievalSnapshot.id)
        )
        with self.database.session_factory() as session:
            return list(session.scalars(statement))


def _as_json_mapping(value: Mapping[str, Any] | Any) -> dict[str, Any]:
    """Turn mappings and Pydantic models into a JSON-compatible dictionary."""
    if isinstance(value, Mapping):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return dict(model_dump(mode="json"))
    raise TypeError("Verdict must be a mapping or a Pydantic model.")


def _optional_mapping(value: object) -> dict[str, Any] | None:
    """Preserve optional JSON-object fields without accepting scalar data."""
    return dict(value) if isinstance(value, Mapping) else None
