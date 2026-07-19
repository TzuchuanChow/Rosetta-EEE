"""FastAPI router for backend evaluation and metrics."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db
from app.models.annotation import CriteriaVersion
from app.services.evaluation import run_evaluation

router = APIRouter()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class MetricsResponse(BaseModel):
    version: int
    backend_name: str
    accuracy: float | None
    precision: float | None
    recall: float | None
    f1_score: float | None
    annotation_count: int
    created_at: str


class EvalRunResponse(BaseModel):
    backend_name: str
    version: int
    train_size: int
    test_size: int
    metrics: dict
    batch_id: str


class EvalListResponse(BaseModel):
    items: list[MetricsResponse]
    total: int


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get("/run", response_model=EvalRunResponse)
async def evaluate(
    backend_name: str = Query("fewshot_llm", description="Backend to evaluate"),
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Run a full evaluation of a backend against held-out annotations.

    Seeds test data if none exists, performs stratified 80/20 split,
    trains backend, scores test set, and persists metrics.
    """
    result = await run_evaluation(session, backend_name=backend_name)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@router.get("/metrics", response_model=EvalListResponse)
async def get_metrics(
    limit: int = Query(50, ge=1, le=200),
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Return all evaluation metrics history."""
    stmt = (
        select(CriteriaVersion)
        .order_by(CriteriaVersion.created_at.desc())
        .limit(limit)
    )
    result = await session.execute(stmt)
    versions: list[CriteriaVersion] = list(result.scalars().all())

    return {
        "items": [
            {
                "version": v.version_number,
                "backend_name": v.backend_name,
                "accuracy": v.accuracy,
                "precision": v.precision,
                "recall": v.recall,
                "f1_score": v.f1_score,
                "annotation_count": v.annotation_count,
                "created_at": v.created_at.isoformat(),
            }
            for v in versions
        ],
        "total": len(versions),
    }


@router.get("/metrics/page", response_model=EvalListResponse)
async def get_metrics_page(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    backend_name: str | None = Query(None),
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Paginated metrics history."""
    base_stmt = select(CriteriaVersion)
    if backend_name:
        base_stmt = base_stmt.where(CriteriaVersion.backend_name == backend_name)

    stmt = base_stmt.order_by(CriteriaVersion.created_at.desc()).offset(offset).limit(limit)
    result = await session.execute(stmt)
    versions: list[CriteriaVersion] = list(result.scalars().all())

    return {
        "items": [
            {
                "version": v.version_number,
                "backend_name": v.backend_name,
                "accuracy": v.accuracy,
                "precision": v.precision,
                "recall": v.recall,
                "f1_score": v.f1_score,
                "annotation_count": v.annotation_count,
                "created_at": v.created_at.isoformat(),
            }
            for v in versions
        ],
        "total": len(versions),
    }