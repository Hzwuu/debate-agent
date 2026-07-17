"""FastAPI application factory for the public Pydantic-only service boundary."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy import text

from debate_agent import __version__
from debate_agent.config import Settings
from debate_agent.exceptions import DebateNotFoundError, DocumentSecurityError, ModelCallError
from debate_agent.retrieval.document_reader import DocumentReadError
from debate_agent.schemas import (
    DebateRequest,
    DebateResponse,
    DeleteResponse,
    DocumentResponse,
    DocumentsResponse,
    HealthResponse,
    TranscriptResponse,
)
from debate_agent.services import AppContainer, create_container


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create an ASGI app whose lifecycle owns exactly one dependency container."""
    configured = settings or Settings()
    container = create_container(configured)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = container
        try:
            yield
        finally:
            container.close()

    app = FastAPI(title="Debate Agent", version=__version__, lifespan=lifespan)
    app.state.container = container
    _install_exception_handlers(app)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def homepage() -> HTMLResponse:
        """Serve a small human-friendly landing page for the API service."""
        return HTMLResponse(
            content="""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Debate Agent</title>
  <style>
    :root { color-scheme: light; font-family: "Microsoft YaHei", system-ui, sans-serif; }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: linear-gradient(135deg, #eef6ff, #f8fafc); color: #172554; }
    main { width: min(720px, calc(100% - 32px)); padding: 42px; border: 1px solid #dbeafe; border-radius: 22px; background: rgba(255,255,255,.94); box-shadow: 0 18px 50px rgba(30, 64, 175, .12); }
    h1 { margin: 0; font-size: clamp(2rem, 5vw, 3.1rem); letter-spacing: -.04em; }
    .description { margin: 14px 0 20px; color: #475569; font-size: 1.05rem; }
    .status { display: inline-flex; gap: 8px; align-items: center; padding: 8px 12px; border-radius: 999px; background: #dcfce7; color: #166534; font-weight: 700; }
    .status::before { content: ""; width: 9px; height: 9px; border-radius: 50%; background: #22c55e; box-shadow: 0 0 0 4px rgba(34,197,94,.15); }
    .actions { display: flex; flex-wrap: wrap; gap: 12px; margin: 28px 0; }
    .button { display: inline-block; padding: 11px 17px; border-radius: 10px; text-decoration: none; font-weight: 700; background: #1d4ed8; color: #fff; }
    .button.secondary { background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
    h2 { margin: 0 0 12px; font-size: 1.1rem; }
    ul { margin: 0; padding: 0; list-style: none; display: grid; gap: 8px; }
    li { padding: 10px 12px; border-radius: 9px; background: #f8fafc; color: #334155; font-family: Consolas, "Courier New", monospace; font-size: .9rem; }
    .method { color: #1d4ed8; font-weight: 800; }
  </style>
</head>
<body>
  <main>
    <h1>Debate Agent</h1>
    <p class="description">多智能体辩论系统 API 服务已正常运行</p>
    <p class="status">当前服务状态：运行中</p>
    <nav class="actions" aria-label="服务入口">
      <a class="button" href="/docs">查看 API 文档</a>
      <a class="button secondary" href="/health">检查服务状态</a>
    </nav>
    <section>
      <h2>主要接口</h2>
      <ul>
        <li><span class="method">POST /debates</span></li>
        <li><span class="method">POST /debates/{debate_id}/run</span></li>
        <li><span class="method">GET /debates/{debate_id}</span></li>
        <li><span class="method">GET /debates/{debate_id}/transcript</span></li>
        <li><span class="method">POST /documents</span></li>
        <li><span class="method">GET /documents</span></li>
      </ul>
    </section>
  </main>
</body>
</html>"""
        )

    @app.post("/debates", response_model=DebateResponse, status_code=201)
    async def create_debate(request: DebateRequest) -> DebateResponse:
        return await _container(app).debates.create(request)

    @app.post("/debates/{debate_id}/run", response_model=DebateResponse)
    async def run_debate(debate_id: str) -> DebateResponse:
        return await _container(app).debates.run(debate_id)

    @app.get("/debates/{debate_id}", response_model=DebateResponse)
    async def get_debate(debate_id: str) -> DebateResponse:
        return await _container(app).debates.get(debate_id)

    @app.get("/debates/{debate_id}/transcript", response_model=TranscriptResponse)
    async def get_transcript(debate_id: str) -> TranscriptResponse:
        return await _container(app).debates.transcript(debate_id)

    @app.post("/documents", response_model=DocumentResponse, status_code=201)
    async def upload_document(file: UploadFile = File(...)) -> DocumentResponse:
        if not file.filename:
            raise HTTPException(status_code=400, detail="A filename is required.")
        payload = await file.read()
        return await _container(app).documents.ingest_upload(file.filename, payload)

    @app.get("/documents", response_model=DocumentsResponse)
    async def list_documents() -> DocumentsResponse:
        return await _container(app).documents.list_documents()

    @app.delete("/documents/{document_id}", response_model=DeleteResponse)
    async def delete_document(document_id: str) -> DeleteResponse:
        if not await _container(app).documents.delete(document_id):
            raise HTTPException(status_code=404, detail="Document was not found.")
        return DeleteResponse(deleted=True)

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        runtime = _container(app)
        return HealthResponse(
            version=__version__,
            database_available=_database_available(runtime),
            api_available=True,
            fts_available=_fts_available(runtime),
            vector_available=runtime.retrieval.vector_store.available,
            model_configured=_model_configured(runtime.settings),
        )

    return app


def _container(app: FastAPI) -> AppContainer:
    """Retrieve the application-owned container without dependency duplication."""
    return app.state.container


def _install_exception_handlers(app: FastAPI) -> None:
    """Map expected domain errors to stable safe HTTP responses."""

    @app.exception_handler(DebateNotFoundError)
    async def missing_debate(_: Request, error: DebateNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(error)})

    @app.exception_handler(DocumentReadError)
    @app.exception_handler(DocumentSecurityError)
    async def invalid_document(
        _: Request,
        error: DocumentReadError | DocumentSecurityError,
    ) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(error)})

    @app.exception_handler(ModelCallError)
    async def model_failure(_: Request, error: ModelCallError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(error)})


def _database_available(container: AppContainer) -> bool:
    try:
        with container.database.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def _fts_available(container: AppContainer) -> bool:
    try:
        with container.database.engine.connect() as connection:
            connection.execute(text("SELECT count(*) FROM chunk_fts"))
        return True
    except Exception:
        return False


def _model_configured(settings: Settings) -> bool:
    """Expose only whether model settings are present; never a secret value."""
    if settings.offline_mock_mode:
        return True
    if settings.model_backend == "local":
        return bool(settings.local_model_base_url and settings.local_model_name)
    return bool(settings.cloud_model_base_url and settings.cloud_model_name)
