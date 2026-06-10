from __future__ import annotations

import logging
import shutil
import sqlite3
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError

from backend.app.config import Settings


logger = logging.getLogger(__name__)
CHROMA_SQLITE_FILENAME = "chroma.sqlite3"


def ensure_runtime_artifacts(settings: Settings) -> None:
    """Prepare runtime-only RAG artifacts before the API serves traffic."""
    chroma_db = settings.rag_chroma_path / CHROMA_SQLITE_FILENAME
    if not chroma_db.exists():
        if not settings.rag_artifact_url:
            raise RuntimeError(
                "ChromaDB artifact is missing at "
                f"{settings.rag_chroma_path}. Set RAG_ARTIFACT_URL or provide "
                "data-source/rag/chroma for local development."
            )
        logger.info("ChromaDB artifact missing; downloading runtime artifact")
        _download_and_extract_chroma(settings)

    _verify_chroma_collection(settings.rag_chroma_path, settings.rag_collection_name)


def _download_and_extract_chroma(settings: Settings) -> None:
    settings.rag_chroma_path.mkdir(parents=True, exist_ok=True)
    archive_path = _download_artifact(
        settings.rag_artifact_url,
        settings.rag_artifact_token,
        settings.rag_chroma_path.parent,
    )
    try:
        _extract_chroma_archive(archive_path, settings.rag_chroma_path)
    finally:
        archive_path.unlink(missing_ok=True)


def _download_artifact(url: str, token: str, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "deadlock-teg-railway-bootstrap"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if "api.github.com" in url and "/assets/" in url:
        headers["Accept"] = "application/octet-stream"

    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".zip",
                dir=str(target_dir),
            ) as tmp:
                shutil.copyfileobj(response, tmp)
                return Path(tmp.name)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Failed to download RAG artifact from RAG_ARTIFACT_URL: {exc}") from exc


def _extract_chroma_archive(archive_path: Path, target_dir: Path) -> None:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            if not members:
                raise RuntimeError("RAG artifact zip is empty.")
            for member in members:
                if member.is_dir():
                    continue
                relative = _normalize_chroma_member(member.filename)
                if relative is None:
                    continue
                destination = _safe_destination(target_dir, relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, destination.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    except zipfile.BadZipFile as exc:
        raise RuntimeError("RAG artifact is not a valid zip file.") from exc


def _normalize_chroma_member(filename: str) -> PurePosixPath | None:
    clean = filename.replace("\\", "/").strip("/")
    if not clean:
        return None
    path = PurePosixPath(clean)
    parts = path.parts
    prefixes = (
        ("data-source", "rag", "chroma"),
        ("chroma",),
    )
    for prefix in prefixes:
        if parts[: len(prefix)] == prefix:
            parts = parts[len(prefix) :]
            break
    if not parts or any(part in {"", ".", ".."} for part in parts):
        return None
    return PurePosixPath(*parts)


def _safe_destination(base_dir: Path, relative_path: PurePosixPath) -> Path:
    base = base_dir.resolve()
    destination = base.joinpath(*relative_path.parts).resolve()
    if destination != base and base not in destination.parents:
        raise RuntimeError(f"Unsafe path in RAG artifact: {relative_path}")
    return destination


def _verify_chroma_collection(chroma_path: Path, collection_name: str) -> None:
    sqlite_path = chroma_path / CHROMA_SQLITE_FILENAME
    if not sqlite_path.exists():
        raise RuntimeError(f"Chroma sqlite file not found after bootstrap: {sqlite_path}")

    uri = f"file:{sqlite_path.as_posix()}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True) as connection:
            row = connection.execute(
                "select id from collections where name = ?",
                (collection_name,),
            ).fetchone()
            if row is None:
                names = [
                    item[0]
                    for item in connection.execute(
                        "select name from collections order by name",
                    ).fetchall()
                ]
                raise RuntimeError(
                    f"Chroma collection '{collection_name}' was not found in {sqlite_path}. "
                    f"Available collections: {', '.join(names) or '<none>'}"
                )
    except sqlite3.Error as exc:
        raise RuntimeError(f"Could not verify Chroma sqlite metadata: {exc}") from exc

    logger.info("ChromaDB collection verified: %s", collection_name)
