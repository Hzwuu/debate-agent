"""One process-wide application container shared by CLI and ASGI entry points."""

from __future__ import annotations

from dataclasses import dataclass, field

from debate_agent.agents import ConAgent, JudgeAgent, ProAgent, TopicAnalyzerAgent
from debate_agent.backends import BackendFactory
from debate_agent.config import Settings
from debate_agent.orchestration.debate import DebateOrchestrator
from debate_agent.retrieval.service import RetrievalService
from debate_agent.storage.database import Database
from debate_agent.storage.repositories import DebateRepository

from .debate_service import DebateService
from .document_service import DocumentService


@dataclass(slots=True)
class AppContainer:
    """Own stateful dependencies once; public callers use its two services only."""

    settings: Settings
    database: Database
    repository: DebateRepository
    retrieval: RetrievalService
    backend_factory: BackendFactory
    pro_agent: ProAgent
    con_agent: ConAgent
    topic_analyzer: TopicAnalyzerAgent
    local_judge: JudgeAgent
    cloud_judge: JudgeAgent
    orchestrator: DebateOrchestrator
    debates: "DebateService" = field(init=False)
    documents: "DocumentService" = field(init=False)

    def __post_init__(self) -> None:
        from .debate_service import DebateService
        from .document_service import DocumentService

        self.debates = DebateService(self)
        self.documents = DocumentService(self)

    def close(self) -> None:
        """Release SQLite resources at application shutdown."""
        self.database.close()


def create_container(settings: Settings | None = None) -> AppContainer:
    """Initialize all runtime dependencies once with a shared participant backend."""
    configured = settings or Settings()
    database = Database(configured.database_url)
    database.initialize()
    repository = DebateRepository(database)
    retrieval = RetrievalService(
        repository,
        documents_path=configured.documents_path,
        max_upload_bytes=configured.max_upload_bytes,
    )
    factory = BackendFactory(configured)
    participant_backend = factory.model()
    if configured.offline_mock_mode:
        local_backend = participant_backend
        cloud_backend = participant_backend
    else:
        local_backend = factory.build("local")
        cloud_backend = factory.build("cloud")
    pro_agent = ProAgent(participant_backend)
    con_agent = ConAgent(participant_backend)
    topic_analyzer = TopicAnalyzerAgent(participant_backend)
    local_judge = JudgeAgent(local_backend)
    cloud_judge = JudgeAgent(cloud_backend)
    orchestrator = DebateOrchestrator(
        repository=repository,
        retrieval=retrieval,
        pro_agent=pro_agent,
        con_agent=con_agent,
        topic_analyzer=topic_analyzer,
        local_judge=local_judge,
        cloud_judge=cloud_judge,
        local_judge_backend=local_backend,
        cloud_judge_backend=cloud_backend,
        max_context_chars=configured.max_context_chars,
    )
    return AppContainer(
        settings=configured,
        database=database,
        repository=repository,
        retrieval=retrieval,
        backend_factory=factory,
        pro_agent=pro_agent,
        con_agent=con_agent,
        topic_analyzer=topic_analyzer,
        local_judge=local_judge,
        cloud_judge=cloud_judge,
        orchestrator=orchestrator,
    )


__all__ = ["AppContainer", "DebateService", "DocumentService", "create_container"]
