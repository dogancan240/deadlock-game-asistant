from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    repo_root: Path
    backend_root: Path

    app_name: str
    app_env: str
    cors_origins: tuple[str, ...]

    database_url: str
    jwt_secret_key: str
    jwt_algorithm: str
    jwt_access_token_expire_minutes: int

    openai_api_key: str
    openai_model: str
    openai_moderation_model: str
    openai_timeout_seconds: float
    openai_max_output_tokens: int
    enable_openai_moderation: bool

    max_input_chars: int
    max_repeated_token_count: int
    retrieval_min_score: float
    require_retrieval_sources: bool
    require_inline_citations: bool

    rag_source: str
    rag_mode: str
    rag_top_k: int
    rag_candidate_k: int
    rag_vector_k: int
    rag_bm25_k: int
    rag_rrf_k: int
    rag_heavy_top_n: int
    rag_local_files_only: bool
    rag_chunks_path: Path
    rag_rules_path: Path
    rag_bm25_index_path: Path
    rag_synonyms_path: Path
    rag_chroma_path: Path
    rag_artifact_url: str
    rag_artifact_token: str
    rag_model_name: str
    rag_model_key: str
    rag_collection_prefix: str
    rag_collection_name: str
    rag_device: str | None
    rag_bm25_only: bool
    rag_vector_only: bool
    rag_expand_query: bool
    rag_enable_ai_query_analyzer: bool

    benchmark_results_dir: Path
    benchmark_logs_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        backend_root = Path(__file__).resolve().parents[1]
        repo_root = backend_root.parent
        try:
            from dotenv import load_dotenv

            load_dotenv(repo_root / ".env", override=False)
            load_dotenv(backend_root / ".env", override=False)
        except ImportError:
            pass

        app_env = os.getenv("APP_ENV", "local")
        is_railway = bool(
            os.getenv("RAILWAY_SERVICE_ID")
            or os.getenv("RAILWAY_PROJECT_ID")
            or os.getenv("RAILWAY_ENVIRONMENT_ID")
        )
        is_deploy = app_env.strip().lower() in {"production", "prod"} or is_railway
        volume_root = Path(os.getenv("RAILWAY_VOLUME_MOUNT_PATH", "/data"))

        def rel_path(name: str, default: str) -> Path:
            value = os.getenv(name, default)
            path = Path(value)
            return path if path.is_absolute() else repo_root / path

        def database_url() -> str:
            default_path = volume_root / "backend" / "deadlock_teg.sqlite3"
            default_url = (
                f"sqlite:///{default_path.as_posix()}"
                if is_deploy
                else "sqlite:///backend/app_data/deadlock_teg.sqlite3"
            )
            raw = os.getenv("DATABASE_URL", default_url)
            if raw == "sqlite:///:memory:":
                return raw
            if raw.startswith("sqlite:///") and not raw.startswith("sqlite:////"):
                sqlite_path = Path(raw.removeprefix("sqlite:///"))
                if not sqlite_path.is_absolute():
                    sqlite_path = repo_root / sqlite_path
                return f"sqlite:///{sqlite_path.as_posix()}"
            return raw

        cors_raw = os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,"
            "http://localhost:3000,http://127.0.0.1:3000,"
            "http://localhost:3001,http://127.0.0.1:3001",
        )
        cors_origins = tuple(origin.strip() for origin in cors_raw.split(",") if origin.strip())

        rag_model_key = os.getenv("RAG_MODEL_KEY", "bge_m3_v2")
        rag_collection_prefix = os.getenv("RAG_COLLECTION_PREFIX", "deadlock_rag")
        default_collection = f"{rag_collection_prefix}_{rag_model_key}"
        default_chroma_path = (
            (volume_root / "rag" / "chroma").as_posix()
            if is_deploy
            else "data-source/rag/chroma"
        )

        return cls(
            repo_root=repo_root,
            backend_root=backend_root,
            app_name=os.getenv("APP_NAME", "Deadlock TEG Backend"),
            app_env=app_env,
            cors_origins=cors_origins,
            database_url=database_url(),
            jwt_secret_key=os.getenv("JWT_SECRET_KEY", "change-me-local-deadlock-teg-secret"),
            jwt_algorithm=os.getenv("JWT_ALGORITHM", "HS256"),
            jwt_access_token_expire_minutes=_int_env("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", 1440),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-5.4-mini"),
            openai_moderation_model=os.getenv("OPENAI_MODERATION_MODEL", "omni-moderation-latest"),
            openai_timeout_seconds=_float_env("OPENAI_TIMEOUT_SECONDS", 60.0),
            openai_max_output_tokens=_int_env("OPENAI_MAX_OUTPUT_TOKENS", 900),
            enable_openai_moderation=_bool_env("ENABLE_OPENAI_MODERATION", True),
            max_input_chars=_int_env("MAX_INPUT_CHARS", 3000),
            max_repeated_token_count=_int_env("MAX_REPEATED_TOKEN_COUNT", 24),
            retrieval_min_score=_float_env("RETRIEVAL_MIN_SCORE", 0.12),
            require_retrieval_sources=_bool_env("REQUIRE_RETRIEVAL_SOURCES", True),
            require_inline_citations=_bool_env("REQUIRE_INLINE_CITATIONS", False),
            rag_source=os.getenv("RAG_SOURCE", "auto"),
            rag_mode=os.getenv("RAG_MODE", "light"),
            rag_top_k=_int_env("RAG_TOP_K", 5),
            rag_candidate_k=_int_env("RAG_CANDIDATE_K", 30),
            rag_vector_k=_int_env("RAG_VECTOR_K", 50),
            rag_bm25_k=_int_env("RAG_BM25_K", 50),
            rag_rrf_k=_int_env("RAG_RRF_K", 60),
            rag_heavy_top_n=_int_env("RAG_HEAVY_TOP_N", 20),
            rag_local_files_only=_bool_env("RAG_LOCAL_FILES_ONLY", True),
            rag_chunks_path=rel_path("RAG_CHUNKS_PATH", "data-source/rag/chunks_v2/all_chunks_v2.jsonl"),
            rag_rules_path=rel_path("RAG_RULES_PATH", "RAG/v2/rules/decision_rules.json"),
            rag_bm25_index_path=rel_path("RAG_BM25_INDEX_PATH", "data-source/rag/bm25-indexes/bge_m3_v2/index.pkl"),
            rag_synonyms_path=rel_path("RAG_SYNONYMS_PATH", "RAG/v2/taxonomy/synonyms.json"),
            rag_chroma_path=rel_path("RAG_CHROMA_PATH", default_chroma_path),
            rag_artifact_url=os.getenv("RAG_ARTIFACT_URL", "").strip(),
            rag_artifact_token=(
                os.getenv("RAG_ARTIFACT_TOKEN", "").strip()
                or os.getenv("GITHUB_TOKEN", "").strip()
            ),
            rag_model_name=os.getenv("RAG_MODEL_NAME", "BAAI/bge-m3"),
            rag_model_key=rag_model_key,
            rag_collection_prefix=rag_collection_prefix,
            rag_collection_name=os.getenv("RAG_COLLECTION_NAME", default_collection),
            rag_device=os.getenv("RAG_DEVICE") or None,
            rag_bm25_only=_bool_env("RAG_BM25_ONLY", False),
            rag_vector_only=_bool_env("RAG_VECTOR_ONLY", False),
            rag_expand_query=_bool_env("RAG_EXPAND_QUERY", True),
            rag_enable_ai_query_analyzer=_bool_env("RAG_ENABLE_AI_QUERY_ANALYZER", False),
            benchmark_results_dir=rel_path("BENCHMARK_RESULTS_DIR", "backend/benchmark/results"),
            benchmark_logs_dir=rel_path("BENCHMARK_LOGS_DIR", "backend/benchmark/logs"),
        )


settings = Settings.from_env()
