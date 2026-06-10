from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.dependencies import get_conversation_service, get_current_user, get_db
from backend.app.models import User
from backend.app.schemas.conversation_schema import (
    ConversationCreate,
    ConversationDetail,
    ConversationSummary,
    DeleteConversationResponse,
)
from backend.app.services.conversation_service import ConversationService


router = APIRouter(prefix="/api", tags=["conversations"])


@router.get("/conversations", response_model=list[ConversationSummary])
def list_conversations(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
) -> list[ConversationSummary]:
    conversations = service.list_conversations(db, current_user)
    return [service.to_summary(conversation) for conversation in conversations]


@router.post("/conversations", response_model=ConversationSummary)
def create_conversation(
    request: ConversationCreate | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationSummary:
    title = request.title if request is not None else None
    conversation = service.create_conversation(db, current_user, title=title)
    return service.to_summary(conversation)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetail:
    conversation = service.get_conversation(db, current_user, conversation_id)
    return service.to_detail(conversation)


@router.delete("/conversations/{conversation_id}", response_model=DeleteConversationResponse)
def delete_conversation(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
) -> DeleteConversationResponse:
    service.delete_conversation(db, current_user, conversation_id)
    return DeleteConversationResponse()
