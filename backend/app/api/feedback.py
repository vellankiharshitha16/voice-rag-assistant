"""Feedback endpoint: record thumbs up/down ratings on assistant messages."""

from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Feedback, Message
from app.schemas import FeedbackRequest, FeedbackResponse

router = APIRouter(tags=["feedback"])


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit thumbs up or down feedback for an assistant message",
)
def submit_feedback(
    payload: FeedbackRequest,
    db: Session = Depends(get_db),
) -> FeedbackResponse:
    """Persist user rating (+1 or -1) and optional comment for a persisted message."""
    message = db.get(Message, payload.message_id)
    if message is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Message '{payload.message_id}' not found.",
        )

    entry = Feedback(
        id=str(uuid4()),
        message_id=payload.message_id,
        rating=payload.rating,
        comment=payload.comment.strip() if payload.comment else None,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return FeedbackResponse.model_validate(entry)
