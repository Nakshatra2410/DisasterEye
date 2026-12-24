"""SQLAlchemy engine, session management, and Base declarative class."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Declarative base for all DisasterEye ORM models."""


def build_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine with pool pre-ping for PostgreSQL reliability."""
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured SQLAlchemy sessionmaker."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def check_database_health(engine: Engine) -> dict[str, str | bool]:
    """Verify live database connectivity and PostGIS availability (when on PostgreSQL)."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            if engine.dialect.name == "postgresql":
                res = conn.execute(text("SELECT PostGIS_Version()")).scalar()
                return {"connected": True, "dialect": "postgresql", "postgis": str(res)}
            return {"connected": True, "dialect": engine.dialect.name, "postgis": "n/a"}
    except Exception as exc:
        return {"connected": False, "error": str(exc)}


@contextmanager
def session_scope(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    """Provide a transactional scope around a series of DB operations."""
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
