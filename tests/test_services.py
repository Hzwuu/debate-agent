"""Public service container contracts shared by CLI and HTTP interfaces."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

import debate_agent.cli as cli
from debate_agent.config import Settings
from debate_agent.schemas import DebateRequest
from debate_agent.services import create_container


async def test_services_create_run_and_map_only_schemas(tmp_path: Path) -> None:
    container = create_container(
        Settings(
            _env_file=None,
            database_url=f"sqlite:///{(tmp_path / 'debate.sqlite3').as_posix()}",
            documents_path=tmp_path / "documents",
        )
    )
    created = await container.debates.create(
        DebateRequest(
            topic="Should city parks receive more funding?",
            pro_position="Yes, public health benefits.",
            con_position="No, budgets are constrained.",
            rounds=1,
        )
    )
    completed = await container.debates.run(created.debate.debate_id)

    assert completed.debate.status == "completed"
    assert completed.verdict is not None
    assert type(completed.transcript[0]).__module__ == "debate_agent.schemas"
    assert container.pro_agent.model_backend is container.con_agent.model_backend


def test_debate_command_prints_chinese_progress_and_verdict(
    monkeypatch,
    tmp_path: Path,
) -> None:
    container = create_container(
        Settings(
            _env_file=None,
            database_url=f"sqlite:///{(tmp_path / 'debate.sqlite3').as_posix()}",
            documents_path=tmp_path / "documents",
        )
    )
    monkeypatch.setattr(cli, "_container", lambda: container)

    result = CliRunner().invoke(
        cli.app,
        [
            "debate",
            "--topic",
            "Should parks add more trees?",
            "--pro",
            "Yes, shade improves health.",
            "--con",
            "No, maintenance costs grow.",
            "--rounds",
            "1",
            "--no-use-retrieval",
        ],
    )

    assert result.exit_code == 0, result.output
    for label in ("当前阶段", "当前发言方", "本轮耗时", "检索资料数量", "最终判决"):
        assert label in result.output
