"""FastAPI application factory for the public Pydantic-only service boundary."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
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
