"""SQLAlchemy engine, session helpers and database bootstrap."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Iterator

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from backend.config import SETTINGS


def ensure_database_exists() -> bool:
    """Create urban_traffic_db if it does not exist. Returns True if created."""
    admin = create_engine(SETTINGS.admin_database_url, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as connection:
            exists = connection.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": SETTINGS.db_name},
            ).scalar()
            if exists:
                return False
            quoted = admin.dialect.identifier_preparer.quote(SETTINGS.db_name)
            connection.execute(text(f"CREATE DATABASE {quoted}"))
            return True
    finally:
        admin.dispose()


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return create_engine(
        SETTINGS.database_url,
        pool_size=5,
        max_overflow=10,
        pool_pre_ping=True,
        pool_recycle=1800,
        future=True,
    )


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False, future=True)


@contextmanager
def session_scope() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def test_connection() -> str:
    with get_engine().connect() as connection:
        return str(connection.execute(text("SELECT current_database()")).scalar())


def database_url_summary() -> str:
    """Safe description without credentials."""
    return f"{SETTINGS.db_host}:{SETTINGS.db_port}/{SETTINGS.db_name}"


def dispose_engine() -> None:
    """Used by tests and CLI tools that need a clean connection pool."""
    get_engine.cache_clear()
    get_session_factory.cache_clear()
