"""Database engine/session management.

Uses SQLAlchemy so the storage backend can be swapped (SQLite -> Postgres)
by changing ``VISTA3D_DATABASE_URL`` only. SQLite is configured with WAL mode
and a busy timeout so the API server and both GPU workers can safely share the
same file concurrently.
"""

from __future__ import annotations

import time

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from .config import get_settings


class Base(DeclarativeBase):
    pass


def _make_engine() -> Engine:
    settings = get_settings()
    url = settings.resolved_database_url
    is_sqlite = url.startswith("sqlite")

    connect_args = {}
    if is_sqlite:
        # Allow the connection to be used across the request/worker threads.
        connect_args = {"check_same_thread": False, "timeout": 30}

    engine = create_engine(
        url,
        connect_args=connect_args,
        future=True,
        pool_pre_ping=True,
    )

    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _record):  # noqa: ANN001
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


_engine: Engine | None = None
_SessionFactory: sessionmaker | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = _make_engine()
    return _engine


def get_session_factory() -> sessionmaker:
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(
            bind=get_engine(), autoflush=False, expire_on_commit=False, future=True
        )
    return _SessionFactory


def init_db() -> None:
    """Create tables if they do not exist.

    The API and both GPU workers may call this concurrently on a fresh SQLite
    file. ``create_all`` checks-then-creates, which is racy across processes
    ("table ... already exists"). Retry briefly and treat that specific error
    as success — whichever process won has already created the schema.
    """
    from . import models  # noqa: F401  (register models on Base.metadata)

    engine = get_engine()
    last_exc: OperationalError | None = None
    for attempt in range(5):
        try:
            Base.metadata.create_all(bind=engine)
            return
        except OperationalError as exc:  # noqa: PERF203
            msg = str(exc).lower()
            if "already exists" in msg:
                return  # another process created the schema first
            last_exc = exc
            time.sleep(0.3 * (attempt + 1))  # e.g. transient "database is locked"
    if last_exc is not None:
        raise last_exc


def reset_engine() -> None:
    """Dispose the cached engine/session factory (used by tests)."""
    global _engine, _SessionFactory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionFactory = None
