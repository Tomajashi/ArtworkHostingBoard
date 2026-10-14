"""Database engine and session plumbing."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .settings import settings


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
    engine = create_engine(settings.database_url, **kwargs)

    if engine.dialect.name == "sqlite":  # dev/test convenience only; prod is Postgres

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - dev only
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA journal_mode=WAL")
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


def init_db(*, with_extensions: bool = True) -> None:
    """Create the schema.

    Production deploys run Alembic; this exists so a fresh checkout, a test run, or the
    phase-0 evaluation CLI can get a working database in one command.
    """
    from . import models  # noqa: F401 - registers the mappers on Base.metadata

    if with_extensions and engine.dialect.name == "postgresql":
        with engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
    Base.metadata.create_all(engine)
