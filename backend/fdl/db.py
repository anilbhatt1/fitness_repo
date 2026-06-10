"""DB engine + session. SQLite by default (runs now, $0); Neon Postgres in deploy via DATABASE_URL."""
from __future__ import annotations

import os

from sqlmodel import Session, SQLModel, create_engine

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./fitness_buddy.db")


def _sqlalchemy_url(url: str) -> str:
    # Neon hands us a bare postgresql:// string; point SQLAlchemy at the psycopg (v3) driver.
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


_url = _sqlalchemy_url(DATABASE_URL)
if _url.startswith("sqlite"):
    _connect_args = {"check_same_thread": False}
    _engine_kwargs = {}
else:
    # prepare_threshold=None disables psycopg3 server-side prepared statements, which Neon's
    # PgBouncer pooler (transaction mode) doesn't support. pool_pre_ping survives idle/suspend.
    _connect_args = {"prepare_threshold": None}
    _engine_kwargs = {"pool_pre_ping": True}

engine = create_engine(_url, echo=False, connect_args=_connect_args, **_engine_kwargs)


def init_db() -> None:
    import fdl.models  # noqa: F401  — register tables before create_all
    SQLModel.metadata.create_all(engine)


def get_session() -> Session:
    return Session(engine)
