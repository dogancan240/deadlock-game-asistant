from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.config import Settings


class Base(DeclarativeBase):
    pass


def _ensure_sqlite_parent(database_url: str) -> None:
    if database_url == "sqlite:///:memory:":
        return
    if not database_url.startswith("sqlite:///"):
        return

    raw_path = database_url.removeprefix("sqlite:///")
    if not raw_path or raw_path == ":memory:":
        return
    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=8)
def get_engine(database_url: str) -> Engine:
    _ensure_sqlite_parent(database_url)
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, future=True)


@lru_cache(maxsize=8)
def get_sessionmaker_for_url(database_url: str) -> sessionmaker[Session]:
    return sessionmaker(
        bind=get_engine(database_url),
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )


def get_sessionmaker(settings: Settings) -> sessionmaker[Session]:
    return get_sessionmaker_for_url(settings.database_url)


def iter_session(settings: Settings) -> Generator[Session, None, None]:
    db = get_sessionmaker(settings)()
    try:
        yield db
    finally:
        db.close()


def init_db(settings: Settings) -> None:
    from backend.app import models  # noqa: F401

    Base.metadata.create_all(bind=get_engine(settings.database_url))
