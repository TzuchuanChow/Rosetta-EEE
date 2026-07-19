"""FastAPI router for backend management and comparison.

Provides endpoints for initialising, inspecting, and comparing the three
scoring backends (few-shot LLM, embedding + re-rank, SetFit classifier).
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.backends import (
    BACKEND_REGISTRY,
    BackendError,
    InsufficientDataError,
    ScoredSentence,
    get_backend,
)
from app.config import settings
from app.db.database import get_db
from app.models.annotation import Annotation, CriteriaVersion
from app.models.sentence import Sentence

backend_router = APIRouter(prefix="/api/backends")


# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------


class BackendInfo(BaseModel):
    name: str
    description: str
    min_annotations: int
    is_ready: bool


class ListBackendsResponse(BaseModel):
    backends: list[BackendInfo]


class InitializeResponse(BaseModel):
    status: str
    annotation_count: int


class BackendStatusResponse(BaseModel):
    name: str
    is_ready: bool
    needs_retraining: bool
    annotation_count_since_init: int


class ScoreRequest(BaseModel):
    sentence_ids: list[str]
    n_to_score: int | None = None


class ScoredSentenceResponse(BaseModel):
    sentence_id: str
    text: str
    score: float
    explanation: str | None = None


class CompareRequest(BaseModel):
    sentence_ids: list[str]
    backends: list[str]


class CompareResultSentence(BaseModel):
    sentence_id: str
    text: str
    scores: dict[str, float | None]


class CompareResponse(BaseModel):
    results: list[CompareResultSentence]
    rankings: dict[str, list[str]]


class CriteriaVersionResponse(BaseModel):
    id: str
    version_number: int
    backend_name: str
    criteria_json: str
    precision_at_10: float | None
    annotation_count: int
    is_active: bool
    created_at: str


# ---------------------------------------------------------------------------
# Backend descriptions for the listing endpoint
# ---------------------------------------------------------------------------

_BACKEND_DESCRIPTIONS: dict[str, str] = {
    "fewshot_llm": (
        "Pure LLM few-shot scoring. Uses Claude with annotated examples "
        "as prompts. No model training needed. Best with 30+ annotations."
    ),
    "embedding_rerank": (
        "Hybrid embedding similarity + LLM re-ranking. Computes centroids "
        "of positive/negative examples for fast recall, then uses Claude "
        "for precision re-ranking of top candidates."
    ),
    "setfit_classifier": (
        "SetFit few-shot classifier. Fine-tunes a sentence-transformer on "
        "user annotations with optional Claude-powered data augmentation. "
        "Fast CPU inference once trained."
    ),
}


# ---------------------------------------------------------------------------
# 1. GET /  — List all available backends
# ---------------------------------------------------------------------------


@backend_router.get("/", response_model=ListBackendsResponse)
async def list_backends() -> dict[str, Any]:
    """Return metadata for every registered scoring backend.

    Each entry includes the backend's name, a human-readable description,
    its minimum annotation count, and whether it is currently ready to
    score (a session-level flag; instantiate a backend to get its real
    readiness state).
    """
    backends: list[dict[str, Any]] = []
    for name, backend_cls in BACKEND_REGISTRY.items():
        description = _BACKEND_DESCRIPTIONS.get(name, backend_cls.__doc__ or "")
        # Instantiate to read class-level attributes and properties.
        try:
            if name == "fewshot_llm":
                instance = backend_cls(api_key=None)
            elif name == "embedding_rerank":
                instance = backend_cls(api_key=None)
            elif name == "setfit_classifier":
                instance = backend_cls(api_key=None)
            else:
                instance = backend_cls()
            is_ready = instance.is_ready
        except Exception:
            # Backend instantiation can fail on missing dependencies
            # (no GPU, no setfit package). Treat as not-ready rather
            # than crashing the /backends listing.
            is_ready = False

        backends.append(
            {
                "name": name,
                "description": description,
                "min_annotations": backend_cls.min_annotations,
                "is_ready": is_ready,
            }
        )

    return {"backends": backends}


# ---------------------------------------------------------------------------
# 2. POST /{backend_name}/initialize  — Initialize a backend
# ---------------------------------------------------------------------------


@backend_router.post("/{backend_name}/initialize", response_model=InitializeResponse)
async def initialize_backend(
    backend_name: str,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Load all annotations from the database and initialise the chosen backend.

    The backend is trained or configured with every annotation currently
    stored in the database.  Returns the number of annotations used.
    """
    # Validate backend name
    if backend_name not in BACKEND_REGISTRY:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown backend: {backend_name!r}. "
            f"Available: {list(BACKEND_REGISTRY.keys())}",
        )

    # Load all annotations with their sentence text
    stmt = select(Annotation, Sentence.text).join(
        Sentence, Annotation.sentence_id == Sentence.id
    )
    result = await session.execute(stmt)
    rows = result.all()

    annotations: list[dict[str, Any]] = []
    for ann, text in rows:
        annotations.append(
            {
                "sentence_id": ann.sentence_id,
                "text": text or "",
                "label": ann.label,
                "annotated_at": ann.annotated_at,
            }
        )

    # Create backend instance
    try:
        if backend_name == "fewshot_llm" or backend_name == "embedding_rerank":
            backend = get_backend(backend_name, api_key=None)
        elif backend_name == "setfit_classifier":
            backend = get_backend(backend_name, api_key=None)
        else:
            backend = get_backend(backend_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        await backend.initialize(annotations)
    except InsufficientDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except BackendError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "status": "initialized",
        "annotation_count": len(annotations),
    }


# ---------------------------------------------------------------------------
# 3. GET /{backend_name}/status  — Get backend status
# ---------------------------------------------------------------------------


@backend_router.get("/{backend_name}/status", response_model=BackendStatusResponse)
async def get_backend_status(
    backend_name: str,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return the current status of a backend.

    Reports whether the backend is ready, whether it needs retraining, and
    how many annotations have been created since the last initialisation.
    """
    if backend_name not in BACKEND_REGISTRY:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown backend: {backend_name!r}. "
            f"Available: {list(BACKEND_REGISTRY.keys())}",
        )

    # Create a fresh backend instance to query its status
    try:
        if backend_name == "fewshot_llm" or backend_name == "embedding_rerank":
            backend = get_backend(backend_name, api_key=None)
        elif backend_name == "setfit_classifier":
            backend = get_backend(backend_name, api_key=None)
        else:
            backend = get_backend(backend_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Count total annotations for context
    count_result = await session.execute(select(func.count(Annotation.id)))
    annotation_count: int = count_result.scalar() or 0

    return {
        "name": backend_name,
        "is_ready": backend.is_ready,
        "needs_retraining": backend.needs_retraining(),
        "annotation_count_since_init": annotation_count,
    }


# ---------------------------------------------------------------------------
# 4. POST /{backend_name}/score  — Score sentences with a backend
# ---------------------------------------------------------------------------


@backend_router.post("/{backend_name}/score")
async def score_with_backend(
    backend_name: str,
    body: ScoreRequest,
    session: AsyncSession = Depends(get_db),
) -> list[ScoredSentenceResponse]:
    """Score specific sentences using the named backend.

    Loads the requested sentences from the database, scores them, and
    returns the results sorted by score descending.
    """
    if backend_name not in BACKEND_REGISTRY:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown backend: {backend_name!r}. "
            f"Available: {list(BACKEND_REGISTRY.keys())}",
        )

    if not body.sentence_ids:
        raise HTTPException(
            status_code=400, detail="At least one sentence_id is required."
        )

    # Load sentences from DB
    stmt = select(Sentence).where(Sentence.id.in_(body.sentence_ids))
    result = await session.execute(stmt)
    sentences = list(result.scalars().all())

    if not sentences:
        raise HTTPException(
            status_code=404,
            detail="No sentences found for the given sentence_ids.",
        )

    sentence_dicts = [{"id": s.id, "text": s.text} for s in sentences]

    # Create backend and check readiness
    try:
        if backend_name == "fewshot_llm" or backend_name == "embedding_rerank":
            backend = get_backend(backend_name, api_key=None)
        elif backend_name == "setfit_classifier":
            backend = get_backend(backend_name, api_key=None)
        else:
            backend = get_backend(backend_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Auto-initialise if not ready
    if not backend.is_ready:
        stmt_ann = select(Annotation, Sentence.text).join(
            Sentence, Annotation.sentence_id == Sentence.id
        )
        ann_result = await session.execute(stmt_ann)
        ann_rows = ann_result.all()

        annotations: list[dict[str, Any]] = []
        for ann, text in ann_rows:
            annotations.append(
                {
                    "sentence_id": ann.sentence_id,
                    "text": text or "",
                    "label": ann.label,
                    "annotated_at": ann.annotated_at,
                }
            )

        try:
            await backend.initialize(annotations)
        except InsufficientDataError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except BackendError as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    try:
        scored = await backend.score(sentence_dicts, n_to_score=body.n_to_score)
    except InsufficientDataError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except BackendError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return [
        ScoredSentenceResponse(
            sentence_id=s.sentence_id,
            text=s.text,
            score=round(s.score, 4),
            explanation=s.explanation,
        )
        for s in scored
    ]


# ---------------------------------------------------------------------------
# 5. POST /compare  — Compare multiple backends
# ---------------------------------------------------------------------------


@backend_router.post("/compare", response_model=CompareResponse)
async def compare_backends(
    body: CompareRequest,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Score the same set of sentences with multiple backends and return a
    side-by-side comparison.

    The response includes per-sentence scores from each backend, plus
    per-backend rankings (sentence_ids sorted by score descending).
    """
    if not body.backends:
        raise HTTPException(
            status_code=400, detail="At least one backend must be specified."
        )

    if not body.sentence_ids:
        raise HTTPException(
            status_code=400, detail="At least one sentence_id is required."
        )

    # Validate backend names
    for name in body.backends:
        if name not in BACKEND_REGISTRY:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown backend: {name!r}. "
                f"Available: {list(BACKEND_REGISTRY.keys())}",
            )

    # Load sentences from DB
    stmt = select(Sentence).where(Sentence.id.in_(body.sentence_ids))
    result = await session.execute(stmt)
    sentences = list(result.scalars().all())

    if not sentences:
        raise HTTPException(
            status_code=404,
            detail="No sentences found for the given sentence_ids.",
        )

    sentence_dicts = [{"id": s.id, "text": s.text} for s in sentences]

    # Load all annotations for initialising backends
    stmt_ann = select(Annotation, Sentence.text).join(
        Sentence, Annotation.sentence_id == Sentence.id
    )
    ann_result = await session.execute(stmt_ann)
    ann_rows = ann_result.all()

    annotations: list[dict[str, Any]] = []
    for ann, text in ann_rows:
        annotations.append(
            {
                "sentence_id": ann.sentence_id,
                "text": text or "",
                "label": ann.label,
                "annotated_at": ann.annotated_at,
            }
        )

    # Instantiate, initialise if needed, and score with each backend
    all_scores: dict[str, dict[str, float | None]] = {}

    for name in body.backends:
        try:
            if name == "fewshot_llm" or name == "embedding_rerank":
                backend = get_backend(name, api_key=None)
            elif name == "setfit_classifier":
                backend = get_backend(name, api_key=None)
            else:
                backend = get_backend(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        # Initialise if needed
        if not backend.is_ready:
            try:
                await backend.initialize(annotations)
            except InsufficientDataError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except BackendError as exc:
                raise HTTPException(status_code=500, detail=str(exc))

        try:
            scored = await backend.score(sentence_dicts, n_to_score=None)
        except InsufficientDataError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except BackendError as exc:
            raise HTTPException(status_code=500, detail=str(exc))

        all_scores[name] = {}
        for s in scored:
            all_scores[name][s.sentence_id] = round(s.score, 4)

    # Build per-sentence results
    results: list[dict[str, Any]] = []
    for sent in sentences:
        scores_for_sent: dict[str, float | None] = {}
        for name in body.backends:
            scores_for_sent[name] = all_scores.get(name, {}).get(sent.id)
        results.append(
            {
                "sentence_id": sent.id,
                "text": sent.text,
                "scores": scores_for_sent,
            }
        )

    # Build per-backend rankings (sentence_ids sorted by score descending)
    rankings: dict[str, list[str]] = {}
    for name in body.backends:
        name_scores = all_scores.get(name, {})
        # Sort sentence_ids by score (descending), putting None values last
        sorted_ids = sorted(
            name_scores.keys(),
            key=lambda sid: (
                name_scores[sid] is None,  # None sorts after all floats
                -(name_scores[sid] or 0.0),
            ),
        )
        rankings[name] = sorted_ids

    return {
        "results": results,
        "rankings": rankings,
    }


# ---------------------------------------------------------------------------
# 6. GET /criteria  — Get extracted criteria
# ---------------------------------------------------------------------------


@backend_router.get("/criteria", response_model=CriteriaVersionResponse)
async def get_criteria(
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return the latest active criteria version across all backends.

    Searches for the most recently created active ``CriteriaVersion``.
    If no active criteria version exists, returns the most recent
    inactive one as a fallback.
    """
    # Prefer the latest active criteria version
    stmt = (
        select(CriteriaVersion)
        .where(CriteriaVersion.is_active.is_(True))
        .order_by(CriteriaVersion.created_at.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    criteria: CriteriaVersion | None = result.scalars().first()

    # Fallback: most recent version of any kind
    if criteria is None:
        stmt = (
            select(CriteriaVersion)
            .order_by(CriteriaVersion.created_at.desc())
            .limit(1)
        )
        result = await session.execute(stmt)
        criteria = result.scalars().first()

    if criteria is None:
        raise HTTPException(
            status_code=404,
            detail="No criteria versions found in the database.",
        )

    return {
        "id": criteria.id,
        "version_number": criteria.version_number,
        "backend_name": criteria.backend_name,
        "criteria_json": criteria.criteria_json,
        "precision_at_10": criteria.precision_at_10,
        "annotation_count": criteria.annotation_count,
        "is_active": criteria.is_active,
        "created_at": criteria.created_at.isoformat(),
    }
