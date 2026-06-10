from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.dependencies import get_chat_service, get_conversation_service, get_current_user, get_db
from backend.app.models import User
from backend.app.schemas.answer_schema import ChatResponse
from backend.app.schemas.chat_schema import ChatRequest
from backend.app.services.chat_service import ChatService
from backend.app.services.conversation_service import ConversationService


router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    chat_service: ChatService = Depends(get_chat_service),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ChatResponse:
    conversation = conversation_service.get_or_create_for_chat(
        db,
        current_user,
        conversation_id=request.conversation_id,
        message=request.message,
    )
    response = chat_service.chat(request)
    conversation_service.save_chat_exchange(
        db,
        conversation,
        user_message=request.message,
        response=response,
    )
    return response.model_copy(update={"conversation_id": conversation.id})
