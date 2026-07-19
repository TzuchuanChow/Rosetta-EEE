"""FastAPI router for grammar point annotation."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db
from app.models.grammar import GrammarPoint
from app.models.sentence import Sentence
from app.services.grammar_annotator import GrammarAnnotator

router = APIRouter()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class GrammarPatternItem(BaseModel):
    id: str
    pattern_name: str
    description: str
    example: str | None
    cefr_level: str | None
    category: str | None


class AnnotateGrammarResponse(BaseModel):
    sentence_id: str
    text: str
    patterns: list[GrammarPatternItem]
    count: int


class BatchAnnotateRequest(BaseModel):
    sentence_ids: list[str] = Field(
        ..., min_length=1, max_length=30,
    )


class BatchAnnotateResponse(BaseModel):
    results: dict[str, list[GrammarPatternItem]]
    total_patterns: int
    sentences_processed: int


class GrammarGroupItem(BaseModel):
    pattern_name: str
    count: int
    description: str
    category: str | None
    cefr_level: str | None


class GrammarListResponse(BaseModel):
    items: list[dict]
    total: int
    limit: int
    offset: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_annotator: GrammarAnnotator | None = None


def _get_annotator() -> GrammarAnnotator:
    global _annotator
    if _annotator is None:
        _annotator = GrammarAnnotator()
    return _annotator


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/{sentence_id}/annotate", response_model=AnnotateGrammarResponse)
async def annotate_sentence_grammar(
    sentence_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Identify grammar patterns in a sentence and persist results.

    Existing grammar annotations for this sentence are replaced.
    """
    stmt = select(Sentence).where(Sentence.id == sentence_id)
    result = await session.execute(stmt)
    sentence: Sentence | None = result.scalar()

    if sentence is None:
        raise HTTPException(status_code=404, detail="Sentence not found")

    # Delete old annotations
    from sqlalchemy import delete as sa_delete
    await session.execute(
        sa_delete(GrammarPoint).where(GrammarPoint.sentence_id == sentence_id)
    )

    # Annotate
    annotator = _get_annotator()
    patterns = await annotator.annotate(sentence.text)

    # Persist
    saved: list[dict] = []
    for p in patterns:
        gp = GrammarPoint(
            id=str(uuid.uuid4()),
            sentence_id=sentence_id,
            pattern_name=p["pattern_name"],
            description=p["description"],
            example=p.get("example"),
            cefr_level=p.get("cefr_level"),
            category=p.get("category"),
            source="llm",
        )
        session.add(gp)
        saved.append({
            "id": gp.id,
            "pattern_name": gp.pattern_name,
            "description": gp.description,
            "example": gp.example,
            "cefr_level": gp.cefr_level,
            "category": gp.category,
        })

    await session.commit()

    return {
        "sentence_id": sentence_id,
        "text": sentence.text,
        "patterns": saved,
        "count": len(saved),
    }


@router.post("/batch-annotate", response_model=BatchAnnotateResponse)
async def batch_annotate_grammar(
    body: BatchAnnotateRequest,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Annotate grammar patterns for multiple sentences in one LLM call."""
    stmt = select(Sentence).where(Sentence.id.in_(body.sentence_ids))
    result = await session.execute(stmt)
    sentences: list[Sentence] = list(result.scalars().all())

    if not sentences:
        raise HTTPException(status_code=404, detail="No sentences found")

    # Delete old annotations
    from sqlalchemy import delete as sa_delete
    await session.execute(
        sa_delete(GrammarPoint).where(
            GrammarPoint.sentence_id.in_(body.sentence_ids)
        )
    )

    # Annotate
    annotator = _get_annotator()
    batch_input = [{"id": s.id, "text": s.text} for s in sentences]
    extracted = await annotator.annotate_batch(batch_input)

    # Persist
    results: dict[str, list[dict]] = {}
    total_patterns = 0

    for s in sentences:
        patterns = extracted.get(s.id, [])
        saved: list[dict] = []
        for p in patterns:
            gp = GrammarPoint(
                id=str(uuid.uuid4()),
                sentence_id=s.id,
                pattern_name=p["pattern_name"],
                description=p["description"],
                example=p.get("example"),
                cefr_level=p.get("cefr_level"),
                category=p.get("category"),
                source="llm",
            )
            session.add(gp)
            saved.append({
                "id": gp.id,
                "pattern_name": gp.pattern_name,
                "description": gp.description,
                "example": gp.example,
                "cefr_level": gp.cefr_level,
                "category": gp.category,
            })
        results[s.id] = saved
        total_patterns += len(saved)

    await session.commit()

    return {
        "results": results,
        "total_patterns": total_patterns,
        "sentences_processed": len(sentences),
    }


@router.get("/", response_model=GrammarListResponse)
async def list_grammar_points(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    category: str | None = Query(None),
    cefr_level: str | None = Query(None),
    sentence_id: str | None = Query(None),
    session: AsyncSession = Depends(get_db),
) -> dict:
    """List grammar points with optional filters."""
    base_stmt = select(GrammarPoint)

    if category:
        base_stmt = base_stmt.where(GrammarPoint.category == category.lower())
    if cefr_level:
        base_stmt = base_stmt.where(GrammarPoint.cefr_level == cefr_level.upper())
    if sentence_id:
        base_stmt = base_stmt.where(GrammarPoint.sentence_id == sentence_id)

    # Count
    count_stmt = select(func.count()).select_from(base_stmt.subquery())
    count_result = await session.execute(count_stmt)
    total: int = count_result.scalar() or 0

    # Paginate
    stmt = base_stmt.order_by(GrammarPoint.created_at.desc()).offset(offset).limit(limit)
    result = await session.execute(stmt)
    items: list[GrammarPoint] = list(result.scalars().all())

    return {
        "items": [
            {
                "id": gp.id,
                "sentence_id": gp.sentence_id,
                "pattern_name": gp.pattern_name,
                "description": gp.description,
                "example": gp.example,
                "cefr_level": gp.cefr_level,
                "category": gp.category,
                "source": gp.source,
                "created_at": gp.created_at.isoformat(),
            }
            for gp in items
        ],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/groups", response_model=list[GrammarGroupItem])
async def list_grammar_groups(
    session: AsyncSession = Depends(get_db),
) -> list[dict]:
    """List aggregated grammar groups with counts for reference page."""
    stmt = (
        select(
            GrammarPoint.pattern_name,
            func.count(GrammarPoint.id).label("count"),
            func.min(GrammarPoint.description).label("description"),
            func.min(GrammarPoint.category).label("category"),
            func.min(GrammarPoint.cefr_level).label("cefr_level"),
        )
        .group_by(GrammarPoint.pattern_name)
        .order_by(func.count(GrammarPoint.id).desc())
        .limit(200)
    )
    result = await session.execute(stmt)

    return [
        {
            "pattern_name": row.pattern_name,
            "count": row.count,
            "description": row.description or "",
            "category": row.category,
            "cefr_level": row.cefr_level,
        }
        for row in result
    ]


@router.get("/{grammar_id}", response_model=dict)
async def get_grammar_point(
    grammar_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Get a single grammar point."""
    stmt = select(GrammarPoint).where(GrammarPoint.id == grammar_id)
    result = await session.execute(stmt)
    gp: GrammarPoint | None = result.scalar()

    if gp is None:
        raise HTTPException(status_code=404, detail="Grammar point not found")

    return {
        "id": gp.id,
        "sentence_id": gp.sentence_id,
        "pattern_name": gp.pattern_name,
        "description": gp.description,
        "example": gp.example,
        "cefr_level": gp.cefr_level,
        "category": gp.category,
        "source": gp.source,
        "created_at": gp.created_at.isoformat(),
    }


@router.delete("/{sentence_id}", response_model=dict)
async def delete_sentence_grammar(
    sentence_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Delete all grammar points for a sentence."""
    from sqlalchemy import delete as sa_delete

    result = await session.execute(
        sa_delete(GrammarPoint).where(GrammarPoint.sentence_id == sentence_id)
    )
    await session.commit()

    return {
        "deleted": result.rowcount,
        "sentence_id": sentence_id,
    }
