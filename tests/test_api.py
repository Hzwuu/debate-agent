"""ASGI contracts for debate, document, and health resources."""

from __future__ import annotations

from pathlib import Path

import httpx

from debate_agent.api import create_app
from debate_agent.config import Settings


async def test_api_homepage_returns_chinese_html(tmp_path: Path) -> None:
    app = create_app(
        Settings(
            _env_file=None,
            database_url=f"sqlite:///{(tmp_path / 'homepage.sqlite3').as_posix()}",
            documents_path=tmp_path / "documents",
        )
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Debate Agent" in response.text
    assert "多智能体辩论系统 API 服务已正常运行" in response.text
    assert "运行中" in response.text
    assert 'href="/docs"' in response.text
    assert 'href="/health"' in response.text
    for endpoint in (
        "POST /debates",
        "POST /debates/{debate_id}/run",
        "GET /debates/{debate_id}",
        "GET /debates/{debate_id}/transcript",
        "POST /documents",
        "GET /documents",
    ):
        assert endpoint in response.text


async def test_api_creates_runs_and_queries_a_debate(tmp_path: Path) -> None:
    app = create_app(
        Settings(
            _env_file=None,
            database_url=f"sqlite:///{(tmp_path / 'debate.sqlite3').as_posix()}",
            documents_path=tmp_path / "documents",
        )
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/debates",
            json={
                "topic": "Should towns expand bicycle lanes?",
                "pro_position": "Yes, safer travel.",
                "con_position": "No, road space is limited.",
                "rounds": 1,
            },
        )
        debate_id = created.json()["debate"]["debate_id"]
        assert (await client.post(f"/debates/{debate_id}/run")).status_code == 200
        assert (await client.get(f"/debates/{debate_id}/transcript")).json()["transcript"]
        upload = await client.post(
            "/documents",
            files={"file": ("evidence.md", b"# Evidence\nBike lanes improve safety.")},
        )
        assert upload.status_code == 201
        document_id = upload.json()["document_id"]
        assert (await client.get("/documents")).json()["documents"][0]["document_id"] == document_id
        assert (await client.delete(f"/documents/{document_id}")).json() == {"deleted": True}
        health = (await client.get("/health")).json()
        assert health["status"] == "ok"
        assert {"api_available", "fts_available", "vector_available", "model_configured"} <= set(health)
        assert (await client.get("/debates/not-a-real-id")).status_code == 404
        assert (
            await client.post("/documents", files={"file": ("unsafe.exe", b"x")})
        ).status_code == 400
