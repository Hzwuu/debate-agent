"""Database setup and transaction handling for SQLite storage."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from .models import Base


class Database:
    """Own an SQLite engine, session factory, and explicit transactions."""

    def __init__(self, url: str) -> None:
        database_url = make_url(url)
        if database_url.get_backend_name() != "sqlite":
            raise ValueError("Database only supports SQLite URLs.")

        options: dict[str, object] = {"connect_args": {"check_same_thread": False}}
        if database_url.database in (None, ":memory:"):
            options["poolclass"] = StaticPool
        self.engine: Engine = create_engine(database_url, **options)
        event.listen(self.engine, "connect", self._enable_foreign_keys)
        self.session_factory = sessionmaker(
            bind=self.engine, autoflush=False, expire_on_commit=False
        )

    @staticmethod
    def _enable_foreign_keys(dbapi_connection: object, _: object) -> None:
        cursor = dbapi_connection.cursor()  # type: ignore[union-attr]
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    def initialize(self) -> None:
        """Create ORM tables and the FTS5 search projection."""
        with self.engine.begin() as connection:
            Base.metadata.create_all(connection)
            connection.execute(
                text(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts "
                    "USING fts5(chunk_id UNINDEXED, document_id UNINDEXED, content)"
                )
            )

    def close(self) -> None:
        """Release pooled SQLite connections; safe to call more than once."""
        self.engine.dispose()

    @contextmanager
    def transaction(self) -> Iterator[Session]:
        """Yield a session that commits atomically or rolls back on error."""
        with self.session_factory() as session:
            with session.begin():
                yield session
