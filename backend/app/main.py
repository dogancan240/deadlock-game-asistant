from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.auth_routes import router as auth_router
from backend.app.api.chat_routes import router as chat_router
from backend.app.api.conversation_routes import router as conversation_router
from backend.app.database import init_db
from backend.app.dependencies import get_settings
from backend.app.rag_bootstrap import ensure_runtime_artifacts
from backend.app.utils.logger import configure_logging


configure_logging()
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_runtime_artifacts(settings)
    init_db(settings)
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(conversation_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": settings.app_name, "env": settings.app_env}
