from __future__ import annotations

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.app.config import Settings
from backend.app.database import get_sessionmaker, init_db
from backend.app.dependencies import (
    get_auth_service,
    get_chat_service,
    get_conversation_service,
    get_db,
    get_settings,
)
from backend.app.main import app
from backend.app.models import User
from backend.app.schemas.answer_schema import ChatResponse, ModelInfo
from backend.app.schemas.chat_schema import ChatRequest
from backend.app.schemas.retrieval_schema import RouteInfo, SourceCitation
from backend.app.security import verify_password
from backend.app.services.auth_service import AuthService
from backend.app.services.conversation_service import ConversationService


class FakeChatService:
    def chat(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(
            answer=f"Answer for {request.message}",
            sources=[
                SourceCitation(
                    chunk_id="chunk-1",
                    title="Test source",
                    chunk_type="test",
                    score=0.5,
                )
            ],
            route=RouteInfo(
                query_type="hero",
                answerability="answerable",
                candidate_source="rules",
            ),
            llm_called=False,
            model=ModelInfo(provider="test", model="fake-chat"),
        )


@pytest.fixture()
def client_context(tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'test.sqlite3').as_posix()}"
    settings = replace(
        Settings.from_env(),
        database_url=database_url,
        jwt_secret_key="test-secret-for-deadlock-teg-auth-tests",
        enable_openai_moderation=False,
    )
    init_db(settings)
    session_factory = get_sessionmaker(settings)

    def override_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_auth_service] = lambda: AuthService(settings)
    app.dependency_overrides[get_conversation_service] = lambda: ConversationService()
    app.dependency_overrides[get_chat_service] = lambda: FakeChatService()

    with TestClient(app) as client:
        yield client, settings

    app.dependency_overrides.clear()


def register(client: TestClient, email: str = "User@Test.com", password: str = "Password1"):
    return client.post(
        "/api/auth/register",
        json={"email": email, "password": password},
    )


def login(client: TestClient, email: str = "user@test.com", password: str = "Password1"):
    return client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )


def auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_register_normalizes_email_and_rejects_duplicate(client_context) -> None:
    client, _settings = client_context

    response = register(client, email="USER@Example.com")

    assert response.status_code == 200
    payload = response.json()
    assert payload["token_type"] == "bearer"
    assert payload["user"]["email"] == "user@example.com"
    assert payload["access_token"]

    duplicate = register(client, email="user@example.COM")

    assert duplicate.status_code == 409
    assert duplicate.json()["detail"] == "An account with this email already exists."


def test_register_rejects_weak_password(client_context) -> None:
    client, _settings = client_context

    response = register(client, password="password")

    assert response.status_code == 422
    assert "Password must be at least 6 characters" in response.text


def test_login_success_failure_and_password_hash(client_context) -> None:
    client, settings = client_context
    register(client, email="Person@Test.com", password="Password1")

    success = login(client, email="PERSON@test.com", password="Password1")
    failure = login(client, email="person@test.com", password="wrongpass")

    assert success.status_code == 200
    assert success.json()["user"]["email"] == "person@test.com"
    assert failure.status_code == 401
    assert failure.json()["detail"] == "Invalid email or password."

    session = get_sessionmaker(settings)()
    try:
        user = session.scalar(select(User).where(User.email == "person@test.com"))
        assert user is not None
        assert user.password_hash != "Password1"
        assert verify_password("Password1", user.password_hash)
    finally:
        session.close()


def test_me_accepts_valid_token_and_rejects_invalid_token(client_context) -> None:
    client, _settings = client_context
    token = register(client).json()["access_token"]

    valid = client.get("/api/auth/me", headers=auth_headers(token))
    invalid = client.get("/api/auth/me", headers=auth_headers("not-a-token"))

    assert valid.status_code == 200
    assert valid.json()["email"] == "user@test.com"
    assert invalid.status_code == 401


def test_chat_rejects_unauthenticated_requests(client_context) -> None:
    client, _settings = client_context

    response = client.post("/api/chat", json={"message": "What should Haze buy?"})

    assert response.status_code == 401


def test_authenticated_chat_creates_and_saves_messages(client_context) -> None:
    client, _settings = client_context
    token = register(client).json()["access_token"]

    chat = client.post(
        "/api/chat",
        headers=auth_headers(token),
        json={"message": "What should Haze buy?", "top_k": 5},
    )

    assert chat.status_code == 200
    conversation_id = chat.json()["conversation_id"]
    assert isinstance(conversation_id, int)

    detail = client.get(
        f"/api/conversations/{conversation_id}",
        headers=auth_headers(token),
    )
    payload = detail.json()

    assert detail.status_code == 200
    assert payload["title"] == "What should Haze buy?"
    assert [message["role"] for message in payload["messages"]] == ["user", "ai"]
    assert payload["messages"][0]["text"] == "What should Haze buy?"
    assert payload["messages"][1]["text"] == "Answer for What should Haze buy?"
    assert payload["messages"][1]["sources"][0]["title"] == "Test source"


def test_conversations_are_isolated_by_user(client_context) -> None:
    client, _settings = client_context
    user_one_token = register(client, email="one@test.com").json()["access_token"]
    user_two_token = register(client, email="two@test.com").json()["access_token"]

    chat = client.post(
        "/api/chat",
        headers=auth_headers(user_one_token),
        json={"message": "How do I rotate?", "top_k": 5},
    )
    conversation_id = chat.json()["conversation_id"]

    user_two_list = client.get("/api/conversations", headers=auth_headers(user_two_token))
    user_two_detail = client.get(
        f"/api/conversations/{conversation_id}",
        headers=auth_headers(user_two_token),
    )
    user_two_delete = client.delete(
        f"/api/conversations/{conversation_id}",
        headers=auth_headers(user_two_token),
    )
    user_one_delete = client.delete(
        f"/api/conversations/{conversation_id}",
        headers=auth_headers(user_one_token),
    )

    assert user_two_list.status_code == 200
    assert user_two_list.json() == []
    assert user_two_detail.status_code == 404
    assert user_two_delete.status_code == 404
    assert user_one_delete.status_code == 200

    user_one_list = client.get("/api/conversations", headers=auth_headers(user_one_token))
    assert user_one_list.json() == []
