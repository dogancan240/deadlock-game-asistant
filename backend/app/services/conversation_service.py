from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.models import Conversation, Message, User
from backend.app.schemas.answer_schema import ChatResponse
from backend.app.schemas.conversation_schema import (
    ConversationDetail,
    ConversationSummary,
    StoredMessage,
)


def title_from_message(message: str) -> str:
    clean = " ".join(message.split())
    if not clean:
        return "New Chat"
    return clean[:30]


def _json_loads(value: str, fallback: Any) -> Any:
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return fallback


class ConversationService:
    def list_conversations(self, db: Session, user: User) -> list[Conversation]:
        statement = (
            select(Conversation)
            .where(Conversation.user_id == user.id)
            .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        )
        return list(db.scalars(statement).all())

    def create_conversation(
        self,
        db: Session,
        user: User,
        *,
        title: str | None = None,
        commit: bool = True,
    ) -> Conversation:
        clean_title = (title or "New Chat").strip()[:120] or "New Chat"
        conversation = Conversation(user_id=user.id, title=clean_title)
        db.add(conversation)
        if commit:
            db.commit()
            db.refresh(conversation)
        else:
            db.flush()
        return conversation

    def get_conversation(self, db: Session, user: User, conversation_id: int) -> Conversation:
        conversation = db.scalar(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.user_id == user.id,
            )
        )
        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found.",
            )
        return conversation

    def get_or_create_for_chat(
        self,
        db: Session,
        user: User,
        *,
        conversation_id: int | None,
        message: str,
    ) -> Conversation:
        if conversation_id is not None:
            return self.get_conversation(db, user, conversation_id)
        return self.create_conversation(
            db,
            user,
            title=title_from_message(message),
            commit=False,
        )

    def save_chat_exchange(
        self,
        db: Session,
        conversation: Conversation,
        *,
        user_message: str,
        response: ChatResponse,
    ) -> None:
        existing_message_count = db.scalar(
            select(func.count(Message.id)).where(Message.conversation_id == conversation.id)
        )
        if existing_message_count == 0 and conversation.title == "New Chat":
            conversation.title = title_from_message(user_message)

        now = datetime.now(timezone.utc)
        conversation.updated_at = now
        db.add(
            Message(
                conversation_id=conversation.id,
                role="user",
                text=user_message,
                sources_json="[]",
                route_json="{}",
                is_error=False,
            )
        )
        db.add(
            Message(
                conversation_id=conversation.id,
                role="ai",
                text=response.answer,
                sources_json=json.dumps(
                    [source.model_dump(mode="json") for source in response.sources]
                ),
                route_json=json.dumps(response.route.model_dump(mode="json")),
                is_error=False,
            )
        )
        db.commit()
        db.refresh(conversation)

    def delete_conversation(self, db: Session, user: User, conversation_id: int) -> None:
        conversation = self.get_conversation(db, user, conversation_id)
        db.delete(conversation)
        db.commit()

    def to_summary(self, conversation: Conversation) -> ConversationSummary:
        return ConversationSummary.model_validate(conversation)

    def to_detail(self, conversation: Conversation) -> ConversationDetail:
        return ConversationDetail(
            id=conversation.id,
            title=conversation.title,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            messages=[self.to_message(message) for message in conversation.messages],
        )

    def to_message(self, message: Message) -> StoredMessage:
        sources = _json_loads(message.sources_json, [])
        route = _json_loads(message.route_json, {})
        return StoredMessage(
            id=message.id,
            role=message.role,
            text=message.text,
            sources=sources if isinstance(sources, list) else [],
            route=route if isinstance(route, dict) else {},
            is_error=message.is_error,
            created_at=message.created_at,
        )
