"""FastAPI router for learning progress tracking with SM-2 spaced repetition."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db
from app.models.learning import LearningRecord
from app.models.sentence import Sentence
from app.services.sm2 import (
    STATUS_NEW,
    STATUS_LEARNING,
    STATUS_REVIEWING,
    STATUS_MASTERED,
    sm2_step,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class RecordReviewRequest(BaseModel):
    sentence_id: str = Field(..., description="Sentence being reviewed")
    quality: int = Field(
        ..., ge=0, le=5,
        description="Recall quality: 0=forgot, 5=perfect",
    )
    notes: str | None = Field(None, description="Optional study notes")


class RecordReviewResponse(BaseModel):
    record_id: str
    sentence_id: str
    status: str
    repetitions: int
    ease_factor: float
    interval_days: int
    next_review: str
    review_count: int
    created: bool  # True if new record was created


class ProgressStats(BaseModel):
    total: int
    by_status: dict[str, int]
    due_count: int  # Items due for review now
    due_today: int
    mastered: int
    average_ease_factor: float


class DueItem(BaseModel):
    record_id: str
    sentence_id: str
    text: str
    status: str
    repetitions: int
    ease_factor: float
    interval_days: int
    next_review: str | None
    last_reviewed: str | None


class DueListResponse(BaseModel):
    items: list[DueItem]
    total: int


class BatchStartRequest(BaseModel):
    sentence_ids: list[str] = Field(
        ..., min_length=1, max_length=100,
        description="Sentence IDs to start learning",
    )


class BatchStartResponse(BaseModel):
    created_count: int


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/record", response_model=RecordReviewResponse)
async def record_review(
    body: RecordReviewRequest,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Record a review of a sentence and compute next SM-2 state.

    Creates a new LearningRecord if one doesn't exist, otherwise updates
    the existing record.
    """
    # Verify sentence exists
    sent_stmt = select(Sentence).where(Sentence.id == body.sentence_id)
    sent_result = await session.execute(sent_stmt)
    if sent_result.scalar() is None:
        raise HTTPException(status_code=404, detail="Sentence not found")

    # Find existing record
    stmt = select(LearningRecord).where(
        LearningRecord.sentence_id == body.sentence_id
    )
    result = await session.execute(stmt)
    record: LearningRecord | None = result.scalar()

    created = False
    if record is None:
        created = True
        record = LearningRecord(
            id=str(uuid.uuid4()),
            sentence_id=body.sentence_id,
            status=STATUS_NEW,
            repetitions=0,
            ease_factor=2.5,
            interval_days=0,
        )

    # Apply SM-2 step
    new_state = sm2_step(
        quality=body.quality,
        repetitions=record.repetitions,
        ease_factor=record.ease_factor,
        interval_days=record.interval_days,
    )

    # Update record
    record.status = new_state["status"]
    record.repetitions = new_state["repetitions"]
    record.ease_factor = new_state["ease_factor"]
    record.interval_days = new_state["interval_days"]
    record.last_reviewed = datetime.now(timezone.utc)
    record.next_review = new_state["next_review"]
    record.review_count += 1

    if body.quality >= 3:
        record.correct_count += 1
    else:
        record.incorrect_count += 1

    if body.notes:
        record.notes = body.notes

    if created:
        session.add(record)

    await session.commit()

    return {
        "record_id": record.id,
        "sentence_id": record.sentence_id,
        "status": record.status,
        "repetitions": record.repetitions,
        "ease_factor": record.ease_factor,
        "interval_days": record.interval_days,
        "next_review": record.next_review.isoformat() if record.next_review else "",
        "review_count": record.review_count,
        "created": created,
    }


@router.get("/stats", response_model=ProgressStats)
async def get_progress_stats(
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Get overall learning progress statistics."""
    # Total records
    total_result = await session.execute(
        select(func.count(LearningRecord.id))
    )
    total: int = total_result.scalar() or 0

    # By status
    status_result = await session.execute(
        select(
            LearningRecord.status,
            func.count(LearningRecord.id),
        ).group_by(LearningRecord.status)
    )
    by_status: dict[str, int] = {
        STATUS_NEW: 0,
        STATUS_LEARNING: 0,
        STATUS_REVIEWING: 0,
        STATUS_MASTERED: 0,
    }
    for row in status_result:
        by_status[row[0]] = row[1]

    # Due now (next_review <= now)
    now = datetime.now(timezone.utc)
    due_result = await session.execute(
        select(func.count(LearningRecord.id)).where(
            LearningRecord.next_review <= now
        )
    )
    due_count: int = due_result.scalar() or 0

    # Due today (same day)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    today_end = today_start.replace(hour=23, minute=59, second=59)
    due_today_result = await session.execute(
        select(func.count(LearningRecord.id)).where(
            LearningRecord.next_review.between(today_start, today_end)
        )
    )
    due_today: int = due_today_result.scalar() or 0

    # Average ease factor
    avg_ef_result = await session.execute(
        select(func.avg(LearningRecord.ease_factor))
    )
    avg_ef: float = avg_ef_result.scalar() or 0.0

    return {
        "total": total,
        "by_status": by_status,
        "due_count": due_count,
        "due_today": due_today,
        "mastered": by_status.get(STATUS_MASTERED, 0),
        "average_ease_factor": round(avg_ef, 2),
    }


@router.get("/due", response_model=DueListResponse)
async def get_due_items(
    limit: int = Query(50, ge=1, le=200),
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Get items due for review, ordered by next_review date ascending."""
    now = datetime.now(timezone.utc)

    stmt = (
        select(LearningRecord)
        .where(LearningRecord.next_review <= now)
        .order_by(LearningRecord.next_review.asc())
        .limit(limit)
    )
    result = await session.execute(stmt)
    records: list[LearningRecord] = list(result.scalars().all())

    items: list[dict] = []
    for record in records:
        # Fetch sentence text
        text_stmt = select(Sentence.text).where(Sentence.id == record.sentence_id)
        text_result = await session.execute(text_stmt)
        text: str | None = text_result.scalar()

        items.append({
            "record_id": record.id,
            "sentence_id": record.sentence_id,
            "text": text or "",
            "status": record.status,
            "repetitions": record.repetitions,
            "ease_factor": record.ease_factor,
            "interval_days": record.interval_days,
            "next_review": record.next_review.isoformat() if record.next_review else None,
            "last_reviewed": record.last_reviewed.isoformat() if record.last_reviewed else None,
        })

    return {"items": items, "total": len(items)}


@router.post("/start", response_model=BatchStartResponse)
async def start_learning(
    body: BatchStartRequest,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Create LearningRecord entries for multiple sentences (status: new).

    Skips sentences that already have a LearningRecord.
    """
    # Find which already have records
    existing_stmt = select(LearningRecord.sentence_id).where(
        LearningRecord.sentence_id.in_(body.sentence_ids)
    )
    existing_result = await session.execute(existing_stmt)
    existing_ids = {row[0] for row in existing_result.fetchall()}

    created = 0
    for sid in body.sentence_ids:
        if sid in existing_ids:
            continue

        # Verify sentence exists
        sent_stmt = select(Sentence.id).where(Sentence.id == sid)
        sent_result = await session.execute(sent_stmt)
        if sent_result.scalar() is None:
            continue

        record = LearningRecord(
            id=str(uuid.uuid4()),
            sentence_id=sid,
            status=STATUS_NEW,
        )
        session.add(record)
        created += 1

    await session.commit()

    return {"created_count": created}


@router.get("/{sentence_id}", response_model=dict)
async def get_sentence_progress(
    sentence_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Get the learning progress for a specific sentence."""
    stmt = select(LearningRecord).where(
        LearningRecord.sentence_id == sentence_id
    )
    result = await session.execute(stmt)
    record: LearningRecord | None = result.scalar()

    if record is None:
        return {
            "sentence_id": sentence_id,
            "has_record": False,
            "status": None,
            "repetitions": 0,
            "ease_factor": 0.0,
            "interval_days": 0,
            "next_review": None,
            "last_reviewed": None,
            "review_count": 0,
        }

    return {
        "has_record": True,
        "record_id": record.id,
        "sentence_id": record.sentence_id,
        "status": record.status,
        "repetitions": record.repetitions,
        "ease_factor": record.ease_factor,
        "interval_days": record.interval_days,
        "next_review": record.next_review.isoformat() if record.next_review else None,
        "last_reviewed": record.last_reviewed.isoformat() if record.last_reviewed else None,
        "review_count": record.review_count,
        "correct_count": record.correct_count,
        "incorrect_count": record.incorrect_count,
        "notes": record.notes,
    }
