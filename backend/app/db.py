"""Database engine and session plumbing."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .settings import settings

log = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parents[1]
MIGRATION_LOCK_ID = 727_274_001  # pg_advisory_lock key: one migrator at a time


class Base(DeclarativeBase):
    pass


def _make_engine():
    kwargs: dict = {
        "pool_pre_ping": True,
        "echo": settings.db_echo,
        "future": True,
    }
    if settings.database_url.startswith("postgresql"):
        kwargs["pool_size"] = settings.db_pool_size
        kwargs["max_overflow"] = settings.db_max_overflow
        kwargs["pool_recycle"] = 1800
    engine = create_engine(settings.database_url, **kwargs)

    if engine.dialect.name == "sqlite":  # dev/test convenience only; prod is Postgres

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - dev only
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=5000")
            cur.close()

    return engine


engine = _make_engine()
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)


@contextmanager
def session_scope() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency: one session per request, committed on a clean exit."""
    with session_scope() as session:
        yield session


def wait_for_database(timeout: float = 120.0) -> None:
    """Block until the database answers (containers start in parallel)."""
    deadline = time.monotonic() + timeout
    delay = 1.0
    while True:
        try:
            with engine.connect() as conn:
                conn.execute(text("select 1"))
            return
        except Exception as exc:
            if time.monotonic() > deadline:
                raise
            log.info("waiting for database (%s)", type(exc).__name__)
            time.sleep(delay)
            delay = min(delay * 2, 10.0)


def init_db(*, with_extensions: bool = True) -> None:
    """Create the schema directly from the models.

    Used by tests, SQLite dev mode and the one-shot CLI commands. Production Postgres
    deploys go through :func:`migrate` so schema changes are versioned.
    """
    from . import models  # noqa: F401 - registers the mappers on Base.metadata

    if engine.dialect.name == "postgresql":
        # revision 0001 runs CREATE EXTENSION vector (needs a superuser, which the
        # bundled pgvector container provides); `with_extensions` is kept for the CLI.
        migrate()
        return
    Base.metadata.create_all(engine)


def migrate() -> None:
    """``alembic upgrade head`` under a Postgres advisory lock (API and worker may race)."""
    from alembic import command
    from alembic.config import Config

    from . import models  # noqa: F401

    cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "migrations"))
    cfg.attributes["configure_logger"] = False
    with engine.connect() as conn:
        if conn.dialect.name == "postgresql":
            conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": MIGRATION_LOCK_ID})
            conn.commit()
        try:
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, "head")
            conn.commit()
        finally:
            if conn.dialect.name == "postgresql":
                conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": MIGRATION_LOCK_ID})
                conn.commit()


def schema_ready() -> bool:
    try:
        return inspect(engine).has_table("images")
    except Exception:  # pragma: no cover - depends on infra
        return False
