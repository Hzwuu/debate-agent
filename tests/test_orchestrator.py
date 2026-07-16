"""End-to-end contract tests for the durable debate state machine."""

from __future__ import annotations

from pathlib import Path

import pytest

from debate_agent.backends import MockBackend
from debate_agent.exceptions import DebateInterruptedError
from debate_agent.orchestration.debate import DebateOrchestrator
from debate_agent.retrieval.service import RetrievalService
from debate_agent.storage.database import Database
from debate_agent.storage.repositories import DebateRepository


@pytest.fixture
def orchestrator(tmp_path: Path) -> DebateOrchestrator:
    database = Database(f"sqlite:///{(tmp_path / 'debate.sqlite3').as_posix()}")
    database.initialize()
    repository = DebateRepository(database)
    backend = MockBackend(retry_delay_seconds=0)
    return DebateOrchestrator(
        repository=repository,
        retrieval=RetrievalService(repository, documents_path=tmp_path / "documents"),
        pro_backend=backend,
        con_backend=backend,
        judge_backend=backend,
    )


async def test_empty_retrieval_completes_and_persists_every_stage(
    orchestrator: DebateOrchestrator,
) -> None:
    result = await orchestrator.run_new(
        topic="Should cities improve bus routes?",
        pro_position="Yes, to improve access.",
        con_position="No, costs may exceed benefits.",
        rounds=1,
        use_retrieval=True,
    )

    stages = orchestrator.repository.list_stages(result.debate.id)
    assert result.debate.status == "completed"
    assert result.verdict is not None
    assert [stage.status for stage in stages] == ["completed"] * len(stages)
    assert len(orchestrator.repository.list_retrieval_snapshots(result.debate.id)) == len(stages)
    assert len(orchestrator.repository.list_model_calls(result.debate.id)) >= len(stages)


async def test_resume_skips_committed_stages(orchestrator: DebateOrchestrator) -> None:
    result = await orchestrator.run_new(
        topic="Should schools start later?",
        pro_position="Yes, it helps sleep.",
        con_position="No, schedules are difficult.",
        rounds=1,
    )
    stage_count = len(orchestrator.repository.list_stages(result.debate.id))

    resumed = await orchestrator.run(result.debate.id)

    assert resumed.debate.status == "completed"
    assert len(orchestrator.repository.list_stages(result.debate.id)) == stage_count


async def test_stage_plan_has_requested_rebuttals_and_two_cross_exam_cycles(
    orchestrator: DebateOrchestrator,
) -> None:
    result = await orchestrator.run_new(
        topic="Should libraries extend weekend hours?",
        pro_position="Yes, it improves access.",
        con_position="No, staffing is expensive.",
        rounds=2,
    )

    stages = orchestrator.repository.list_stages(result.debate.id)
    kinds = [stage.stage_type for stage in stages]
    assert kinds[:3] == ["topic_analysis", "pro_opening", "con_opening"]
    assert kinds.count("pro_rebuttal") == kinds.count("con_rebuttal") == 2
    assert kinds.count("pro_question") == kinds.count("con_answer") == 2
    assert kinds.count("con_question") == kinds.count("pro_answer") == 2
    assert kinds[-3:] == ["pro_closing", "con_closing", "judgment"]
    assert all("citation_audit" in stage.output_payload for stage in stages if stage.side)


async def test_cloud_judge_failure_uses_local_fallback_and_interruption_resumes(
    tmp_path: Path,
) -> None:
    database = Database(f"sqlite:///{(tmp_path / 'debate.sqlite3').as_posix()}")
    database.initialize()
    repository = DebateRepository(database)
    local = MockBackend(retry_delay_seconds=0)
    cloud = MockBackend(failure_mode="api_error", retry_delay_seconds=0)
    orchestrator = DebateOrchestrator(
        repository=repository,
        retrieval=RetrievalService(repository, documents_path=tmp_path / "documents"),
        pro_backend=local,
        con_backend=local,
        local_judge_backend=local,
        cloud_judge_backend=cloud,
    )
    debate = repository.create_debate(
        topic="Should clinics offer evening appointments?",
        pro_position="Yes, it improves access.",
        con_position="No, it increases costs.",
        rounds=1,
        use_retrieval=True,
        judge_backend="cloud",
    )
    orchestrator.inject_interrupt_after = "con_opening"

    with pytest.raises(DebateInterruptedError):
        await orchestrator.run(debate.id)

    assert repository.get_debate(debate.id).status == "interrupted"  # type: ignore[union-attr]
    committed = len(repository.list_stages(debate.id))
    resumed = await orchestrator.run(debate.id)

    assert resumed.status == "completed"
    assert resumed.judge_backend_used == "local"
    assert len(repository.list_stages(debate.id)) > committed
    assert any(
        call.status == "failed" and call.purpose == "judgment"
        for call in repository.list_model_calls(debate.id)
    )
