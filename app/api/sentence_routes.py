"""FastAPI router for sentence-level operations (CEFR grading, etc.)."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db
from app.models.sentence import Sentence
from app.services.cefr_grader import CEFRGrader

router = APIRouter()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class GradeResponse(BaseModel):
    sentence_id: str
    text: str
    cefr_level: str
    graded_at: str


class BatchGradeRequest(BaseModel):
    sentence_ids: list[str] = Field(
        ..., min_length=1, max_length=50,
        description="Sentence IDs to grade (1–50 per batch)",
    )


class BatchGradeResult(BaseModel):
    sentence_id: str
    text: str
    cefr_level: str


class BatchGradeResponse(BaseModel):
    results: list[BatchGradeResult]
    graded_count: int


class SentenceListResponse(BaseModel):
    sentences: list[dict]
    total: int
    limit: int
    offset: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_grader: CEFRGrader | None = None


def _get_grader() -> CEFRGrader:
    global _grader
    if _grader is None:
        _grader = CEFRGrader()
    return _grader


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/{sentence_id}/grade", response_model=GradeResponse)
async def grade_sentence(
    sentence_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Grade a single sentence with a CEFR level and persist the result.

    Returns the CEFR level (A1–C2) and updates the sentence record.
    """
    stmt = select(Sentence).where(Sentence.id == sentence_id)
    result = await session.execute(stmt)
    sentence: Sentence | None = result.scalar()

    if sentence is None:
        raise HTTPException(status_code=404, detail="Sentence not found")

    grader = _get_grader()
    level = await grader.grade_sentence(sentence.text)

    # Persist
    sentence.cefr_level = level
    await session.commit()

    return {
        "sentence_id": sentence.id,
        "text": sentence.text,
        "cefr_level": level,
        "graded_at": datetime.now(timezone.utc).isoformat(),
    }


@router.post("/batch-grade", response_model=BatchGradeResponse)
async def batch_grade_sentences(
    body: BatchGradeRequest,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Grade multiple sentences with CEFR levels in a single LLM call.

    Accepts up to 50 sentence IDs.  Results are persisted to the database.
    """
    # Fetch sentences
    stmt = select(Sentence).where(Sentence.id.in_(body.sentence_ids))
    result = await session.execute(stmt)
    sentences: list[Sentence] = list(result.scalars().all())

    if not sentences:
        raise HTTPException(status_code=404, detail="No sentences found")

    # Build id → text mapping
    sentence_map = {s.id: s for s in sentences}

    grader = _get_grader()
    batch_input = [{"id": s.id, "text": s.text} for s in sentences]
    graded = await grader.grade_batch(batch_input)

    # Persist
    for item in graded:
        sid = item["sentence_id"]
        level = item["cefr_level"]
        if sid in sentence_map:
            sentence_map[sid].cefr_level = level

    await session.commit()

    return {
        "results": [
            {
                "sentence_id": item["sentence_id"],
                "text": sentence_map.get(item["sentence_id"], Sentence(text="")).text,
                "cefr_level": item["cefr_level"],
            }
            for item in graded
        ],
        "graded_count": len(graded),
    }


@router.get("/{sentence_id}", response_model=dict)
async def get_sentence(
    sentence_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Get a single sentence with all its fields."""
    stmt = select(Sentence).where(Sentence.id == sentence_id)
    result = await session.execute(stmt)
    sentence: Sentence | None = result.scalar()

    if sentence is None:
        raise HTTPException(status_code=404, detail="Sentence not found")

    return {
        "id": sentence.id,
        "text": sentence.text,
        "clean_text": sentence.clean_text,
        "start_ms": sentence.start_ms,
        "end_ms": sentence.end_ms,
        "duration_ms": sentence.duration_ms,
        "index": sentence.index,
        "language": sentence.language,
        "source_file_id": sentence.source_file_id,
        "cefr_level": sentence.cefr_level,
        "metadata_json": sentence.metadata_json,
        "created_at": sentence.created_at.isoformat(),
    }
