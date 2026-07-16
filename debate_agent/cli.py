"""Typer command-line interface backed solely by application services."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from debate_agent.config import Settings
from debate_agent.exceptions import DebateNotFoundError, DocumentSecurityError, ModelCallError
from debate_agent.schemas import DebateRequest
from debate_agent.services import create_container


app = typer.Typer(help="Run persistent, evidence-aware multi-agent debates.")


def _container():
    """Create one CLI process container with settings loaded once per invocation."""
    return create_container(Settings())


@app.command()
def debate(
    topic: Annotated[str, typer.Option(help="The question to debate.")],
    pro: Annotated[str, typer.Option(help="Affirmative position.")],
    con: Annotated[str, typer.Option(help="Negative position.")],
    rounds: Annotated[int, typer.Option(min=1, max=5)] = 2,
    use_retrieval: Annotated[bool, typer.Option("--use-retrieval/--no-use-retrieval")] = True,
    judge_backend: Annotated[str, typer.Option(help="local or cloud")] = "cloud",
) -> None:
    """Create and run a debate while showing compact Chinese progress lines."""
    if judge_backend not in {"local", "cloud"}:
        raise typer.BadParameter("judge-backend must be local or cloud")
    container = _container()

    async def observe(event: dict[str, object]) -> None:
        speaker = str(event.get("side") or "裁判")
        typer.echo(f"当前阶段: {event['stage']}")
        typer.echo(f"当前发言方: {speaker}")
        typer.echo(f"本轮耗时: {event['elapsed_ms']} ms")
        typer.echo(f"检索资料数量: {event['evidence_count']}")

    async def execute() -> None:
        request = DebateRequest(
            topic=topic,
            pro_position=pro,
            con_position=con,
            rounds=rounds,
            use_retrieval=use_retrieval,
            judge_backend=judge_backend,
        )
        result = await container.debates.create_and_run(request, stage_observer=observe)
        assert result.verdict is not None
        typer.echo(
            "最终判决: "
            f"{result.verdict.winner} "
            f"(正方 {result.verdict.pro_score.total_score}, "
            f"反方 {result.verdict.con_score.total_score})"
        )

    try:
        asyncio.run(execute())
    except (ModelCallError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    finally:
        container.close()


@app.command()
def ingest(path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]) -> None:
    """Ingest a TXT, Markdown, or PDF document into local retrieval."""
    container = _container()
    try:
        document = asyncio.run(container.documents.ingest_path(path))
        typer.echo(f"已导入: {document.document_id} {document.filename}")
    except (DocumentSecurityError, ValueError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    finally:
        container.close()


@app.command(name="documents")
def documents_command() -> None:
    """List all locally ingested evidence documents."""
    container = _container()
    try:
        response = asyncio.run(container.documents.list_documents())
        for document in response.documents:
            typer.echo(f"{document.document_id}\t{document.filename}\t{document.size_bytes}")
    finally:
        container.close()


@app.command()
def show(debate_id: Annotated[str, typer.Argument()]) -> None:
    """Display a persisted transcript and, when available, its verdict."""
    container = _container()
    try:
        response = asyncio.run(container.debates.get(debate_id))
        typer.echo(f"{response.debate.topic} [{response.debate.status}]")
        for speech in response.transcript:
            typer.echo(f"{speech.side}/{speech.round_type}: {speech.public_response}")
        if response.verdict is not None:
            typer.echo(f"最终判决: {response.verdict.winner}")
    except DebateNotFoundError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    finally:
        container.close()


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
) -> None:
    """Start the FastAPI service."""
    uvicorn.run("debate_agent.main:app", host=host, port=port)
