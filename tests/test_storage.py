"""Behavioral tests for the SQLite persistence layer."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import timezone
from pathlib import Path

import pytest
from sqlalchemy import text

from debate_agent.storage.database import Database
from debate_agent.storage.repositories import DebateRepository


@pytest.fixture
def repository(tmp_path: Path) -> Iterator[DebateRepository]:
    """Create an isolated SQLite database for each test."""
    database = Database(f"sqlite:///{(tmp_path / 'debates.sqlite3').as_posix()}")
    database.initialize()
    try:
        yield DebateRepository(database)
    finally:
        database.close()


def test_database_close_is_idempotent(tmp_path: Path) -> None:
    """Closing a SQLite database releases resources without requiring call guards."""
    database = Database(f"sqlite:///{(tmp_path / 'close.sqlite3').as_posix()}")
    database.initialize()

    database.close()
    database.close()


def test_create_debate_persists_all_requested_fields(
    repository: DebateRepository,
) -> None:
    """A debate can be created and read back with its initial state intact."""
    created = repository.create_debate(
        topic="Should cities restrict private cars in dense downtown areas?",
        pro_position="Restrictions reduce pollution and congestion.",
        con_position="Restrictions can unfairly limit mobility.",
        rounds=3,
        use_retrieval=False,
        judge_backend="local",
    )

    stored = repository.get_debate(created.id)

    assert stored is not None
    assert stored.id == created.id
    assert stored.topic == created.topic
    assert stored.pro_position == "Restrictions reduce pollution and congestion."
    assert stored.con_position == "Restrictions can unfairly limit mobility."
    assert stored.rounds == 3
    assert stored.use_retrieval is False
    assert stored.judge_backend == "local"
    assert stored.status == "pending"
    assert stored.created_at is not None
    assert stored.updated_at is not None


def test_stage_lifecycle_records_status_timestamps_and_errors(
    repository: DebateRepository,
) -> None:
    """Stages are addressable events whose start and finish state is retained."""
    debate = repository.create_debate(
        topic="Should cities restrict private cars?",
        pro_position="Yes, to reduce pollution.",
        con_position="No, because access matters.",
        rounds=2,
        use_retrieval=True,
        judge_backend="cloud",
    )

    started = repository.record_stage_started(
        debate.id,
        stage_type="opening",
        sequence=1,
        side="pro",
        round_number=1,
        input_payload={"prompt": "Make the opening argument."},
    )
    finished = repository.record_stage_finished(
        started.id,
        status="failed",
        error="model unavailable",
        output_payload={"retryable": True},
    )

    assert started.status == "running"
    assert started.started_at is not None
    assert finished.status == "failed"
    assert finished.finished_at is not None
    assert finished.error == "model unavailable"
    assert finished.output_payload == {"retryable": True}
    assert repository.get_stage(started.id).id == started.id  # type: ignore[union-attr]
    assert [stage.id for stage in repository.list_stages(debate.id)] == [started.id]


def test_speeches_are_persisted_in_sequence_order(
    repository: DebateRepository,
) -> None:
    """Transcript reads remain ordered even when turns arrive out of order."""
    debate = repository.create_debate(
        topic="Should cities restrict private cars?",
        pro_position="Yes, to reduce pollution.",
        con_position="No, because access matters.",
        rounds=2,
        use_retrieval=True,
        judge_backend="cloud",
    )

    repository.add_speech(
        debate.id,
        sequence=2,
        round_number=1,
        round_type="opening",
        side="con",
        content="A restriction can place an unfair burden on disabled residents.",
        summary="Access is a core concern.",
        public_response="Keep essential trips practical.",
    )
    first = repository.add_speech(
        debate.id,
        sequence=1,
        round_number=1,
        round_type="opening",
        side="pro",
        content="Fewer cars make dense centres healthier and more reliable.",
        summary="Health and transit improve.",
        claims=[{"text": "Traffic pollution harms health.", "claim_type": "fact"}],
        public_response="Prioritize people over through traffic.",
    )

    stored = repository.list_speeches(debate.id)

    assert [speech.sequence for speech in stored] == [1, 2]
    assert stored[0].id == first.id
    assert stored[0].claims == [
        {"text": "Traffic pollution harms health.", "claim_type": "fact"}
    ]
    assert stored[1].side == "con"


def test_documents_chunks_and_fts_index_are_persisted(
    repository: DebateRepository,
) -> None:
    """Document metadata, chunks, and the FTS search projection are all stored."""
    document = repository.create_document(
        filename="city-mobility.pdf",
        content_type="application/pdf",
        size_bytes=512,
        page_count=2,
        source_text="Cars create substantial congestion in dense city centres.",
    )
    chunks = repository.replace_chunks(
        document.id,
        [
            {
                "content": "Congestion pricing reduces private-car trips.",
                "page_number": 1,
                "metadata": {"section": "findings"},
            },
            {
                "content": "Accessible alternatives must be funded.",
                "page_number": 2,
                "metadata": {"section": "recommendations"},
            },
        ],
    )

    documents = repository.list_documents()
    with repository.database.engine.connect() as connection:
        table_names = {
            row[0]
            for row in connection.execute(
                text("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")
            )
        }
        indexed_count = connection.scalar(
            text("SELECT COUNT(*) FROM chunk_fts WHERE document_id = :document_id"),
            {"document_id": document.id},
        )

    assert [stored.id for stored in documents] == [document.id]
    assert documents[0].source_text == document.source_text
    assert [chunk.ordinal for chunk in chunks] == [0, 1]
    assert chunks[0].metadata_json == {"section": "findings"}
    assert "chunk_fts" in table_names
    assert indexed_count == 2


def test_replace_chunks_removes_old_orm_and_fts_entries(
    repository: DebateRepository,
) -> None:
    """Replacing chunks removes every prior chunk from both storage projections."""
    document = repository.create_document(
        filename="evidence.txt",
        content_type="text/plain",
        size_bytes=64,
        page_count=1,
    )
    old_chunks = repository.replace_chunks(
        document.id,
        [
            {"content": "Obsolete evidence about traffic.", "page_number": 1},
            {"content": "Obsolete evidence about emissions.", "page_number": 1},
        ],
    )
    new_chunks = repository.replace_chunks(
        document.id,
        [{"content": "Current evidence supports congestion pricing.", "page_number": 1}],
    )

    orm_chunks = repository.list_chunks(document.id)
    with repository.database.engine.connect() as connection:
        fts_rows = connection.execute(
            text(
                "SELECT chunk_id, content FROM chunk_fts "
                "WHERE document_id = :document_id"
            ),
            {"document_id": document.id},
        ).all()

    old_ids = {chunk.id for chunk in old_chunks}
    old_contents = {chunk.content for chunk in old_chunks}
    new_ids = {chunk.id for chunk in new_chunks}
    new_contents = {chunk.content for chunk in new_chunks}
    orm_ids = {chunk.id for chunk in orm_chunks}
    orm_contents = {chunk.content for chunk in orm_chunks}
    fts_ids = {row.chunk_id for row in fts_rows}
    fts_contents = {row.content for row in fts_rows}

    assert old_ids.isdisjoint(orm_ids)
    assert old_contents.isdisjoint(orm_contents)
    assert old_ids.isdisjoint(fts_ids)
    assert old_contents.isdisjoint(fts_contents)
    assert new_ids == orm_ids == fts_ids
    assert new_contents == orm_contents == fts_contents


def test_delete_document_removes_document_chunks_and_fts_rows(
    repository: DebateRepository,
) -> None:
    """Deleting an upload leaves no ORM or FTS records behind."""
    document = repository.create_document(
        filename="evidence.txt",
        content_type="text/plain",
        size_bytes=32,
        page_count=1,
        source_text="Evidence text.",
    )
    repository.replace_chunks(
        document.id,
        [{"content": "Evidence supports the policy.", "page_number": 1}],
    )

    deleted = repository.delete_document(document.id)

    with repository.database.engine.connect() as connection:
        indexed_count = connection.scalar(
            text("SELECT COUNT(*) FROM chunk_fts WHERE document_id = :document_id"),
            {"document_id": document.id},
        )
    assert deleted is True
    assert repository.list_documents() == []
    assert repository.list_chunks(document.id) == []
    assert indexed_count == 0


def test_model_calls_and_verdicts_are_persisted(
    repository: DebateRepository,
) -> None:
    """Model audit records and final judge results survive later reads."""
    debate = repository.create_debate(
        topic="Should cities restrict private cars?",
        pro_position="Yes, to reduce pollution.",
        con_position="No, because access matters.",
        rounds=2,
        use_retrieval=True,
        judge_backend="cloud",
    )
    model_call = repository.record_model_call(
        debate.id,
        backend="cloud",
        model_name="judge-model",
        purpose="judge",
        request_payload={"temperature": 0.2},
        response_payload={"request_id": "req-1"},
        input_tokens=120,
        output_tokens=80,
    )
    verdict = repository.save_verdict(
        debate.id,
        {
            "winner": "pro",
            "rationale": "The pro side supported its central causal claims.",
            "pro_score": {"total_score": 92},
            "con_score": {"total_score": 84},
            "decisive_points": ["Direct rebuttal of access concerns."],
        },
    )

    stored_calls = repository.list_model_calls(debate.id)
    stored_verdict = repository.get_verdict(debate.id)

    assert stored_calls[0].id == model_call.id
    assert stored_calls[0].input_tokens == 120
    assert stored_calls[0].response_payload == {"request_id": "req-1"}
    assert verdict.winner == "pro"
    assert stored_verdict is not None
    assert stored_verdict.verdict_payload["con_score"] == {"total_score": 84}


def test_retrieval_snapshots_preserve_context_and_ranked_results(
    repository: DebateRepository,
) -> None:
    """A stage can retain the exact retrieved evidence that informed it."""
    debate = repository.create_debate(
        topic="Should cities restrict private cars?",
        pro_position="Yes, to reduce pollution.",
        con_position="No, because access matters.",
        rounds=2,
        use_retrieval=True,
        judge_backend="cloud",
    )

    snapshot = repository.save_retrieval_snapshot(
        debate.id,
        query="evidence about congestion pricing",
        results=[{"chunk_id": "chunk-1", "score": 0.92}],
        context="Congestion pricing reduces peak private-car trips.",
    )

    stored = repository.list_retrieval_snapshots(debate.id)

    assert stored[0].id == snapshot.id
    assert stored[0].query == "evidence about congestion pricing"
    assert stored[0].results == [{"chunk_id": "chunk-1", "score": 0.92}]


def test_transaction_rolls_back_stage_when_enclosing_work_fails(
    repository: DebateRepository,
) -> None:
    """An exception inside one transaction does not leave a partial stage record."""
    debate = repository.create_debate(
        topic="Should cities restrict private cars?",
        pro_position="Yes, to reduce pollution.",
        con_position="No, because access matters.",
        rounds=2,
        use_retrieval=True,
        judge_backend="cloud",
    )

    with pytest.raises(RuntimeError, match="abort stage"):
        with repository.database.transaction() as session:
            repository.record_stage_started(
                debate.id,
                stage_type="opening",
                sequence=1,
                side="pro",
                round_number=1,
                session=session,
            )
            raise RuntimeError("abort stage")

    assert repository.list_stages(debate.id) == []


def test_caller_transaction_rolls_back_stage_and_speech_together(
    repository: DebateRepository,
) -> None:
    """Caller-owned transactions never leak independently committed repository writes."""
    debate = repository.create_debate(
        topic="Should cities restrict private cars?",
        pro_position="Yes, to reduce pollution.",
        con_position="No, because access matters.",
        rounds=2,
        use_retrieval=True,
        judge_backend="cloud",
    )

    with pytest.raises(RuntimeError, match="abort debate work"):
        with repository.database.transaction() as session:
            stage = repository.record_stage_started(
                debate.id,
                stage_type="opening",
                sequence=1,
                side="pro",
                round_number=1,
                session=session,
            )
            repository.add_speech(
                debate.id,
                stage_id=stage.id,
                sequence=1,
                round_number=1,
                round_type="opening",
                side="pro",
                content="A car restriction reduces congestion.",
                summary="Restrictions can improve mobility.",
                public_response="Prioritize public space.",
                session=session,
            )
            raise RuntimeError("abort debate work")

    assert len(repository.list_stages(debate.id)) == 0
    assert len(repository.list_speeches(debate.id)) == 0


def test_reloaded_timestamps_are_normalized_to_utc(
    repository: DebateRepository,
) -> None:
    """SQLite reads retain an explicit UTC timezone for persisted timestamps."""
    debate = repository.create_debate(
        topic="Should cities restrict private cars?",
        pro_position="Yes, to reduce pollution.",
        con_position="No, because access matters.",
        rounds=2,
        use_retrieval=True,
        judge_backend="cloud",
    )
    stage = repository.record_stage_started(
        debate.id,
        stage_type="opening",
        sequence=1,
        side="pro",
        round_number=1,
    )
    repository.record_stage_finished(stage.id)

    stored_debate = repository.get_debate(debate.id)
    stored_stage = repository.get_stage(stage.id)

    assert stored_debate is not None
    assert stored_stage is not None
    assert stored_debate.created_at.tzinfo == timezone.utc
    assert stored_debate.updated_at.tzinfo == timezone.utc
    assert stored_stage.started_at is not None
    assert stored_stage.finished_at is not None
    assert stored_stage.created_at.tzinfo == timezone.utc
    assert stored_stage.started_at.tzinfo == timezone.utc
    assert stored_stage.finished_at.tzinfo == timezone.utc
