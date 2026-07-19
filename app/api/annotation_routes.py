"""FastAPI router for the annotation system and active learning loop."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.backends import get_backend
from app.config import settings
from app.db.database import get_db
from app.models.annotation import Annotation, BackendComparison, CriteriaVersion
from app.models.sentence import Sentence

annotation_router = APIRouter(prefix="/api/annotations")


# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------


class AnnotationItem(BaseModel):
    sentence_id: str
    label: bool
    batch_id: str | None = None
    reason_category: str | None = None


class SubmitAnnotationsRequest(BaseModel):
    annotations: list[AnnotationItem]


class SubmitAnnotationsResponse(BaseModel):
    saved_count: int
    total_annotations: int


class AnnotationHistoryItem(BaseModel):
    id: str
    sentence_id: str
    sentence_text: str
    label: bool
    reason_category: str | None
    backend_used: str | None
    backend_score: float | None
    batch_id: str | None
    annotated_at: str


class PaginatedAnnotationsResponse(BaseModel):
    items: list[AnnotationHistoryItem]
    total: int
    limit: int
    offset: int


class SourceStats(BaseModel):
    total: int
    positive: int
    negative: int


class AnnotationStatsResponse(BaseModel):
    total_annotated: int
    total_positive: int
    total_negative: int
    by_source: dict[str, SourceStats]
    recent_batches: list[dict[str, Any]]


# --- Active learning schemas ---


class ActiveLearningStartRequest(BaseModel):
    source_id: str | None = None
    backend_name: str | None = None
    batch_size: int = 20


class ScoredSentenceResponse(BaseModel):
    sentence_id: str
    text: str
    score: float
    explanation: str | None = None


class ActiveLearningStartResponse(BaseModel):
    batch_id: str
    backend_name: str
    candidates: list[ScoredSentenceResponse]


class BatchResultItem(BaseModel):
    sentence_id: str
    label: bool


class ActiveLearningSubmitRequest(BaseModel):
    batch_id: str
    results: list[BatchResultItem]


class ActiveLearningSubmitResponse(BaseModel):
    saved_count: int
    precision_at_k: float | None = None
    backend_needs_retraining: bool


class BatchDetailItem(BaseModel):
    sentence_id: str
    sentence_text: str
    label: bool | None
    score: float | None
    explanation: str | None


class BatchDetailResponse(BaseModel):
    batch_id: str
    backend_name: str | None
    annotations: list[BatchDetailItem]


class CompareBackendsRequest(BaseModel):
    source_id: str | None = None
    backends: list[str]
    batch_size: int = 20


class ComparisonEntry(BaseModel):
    sentence_id: str
    text: str
    scores: dict[str, float | None]
    explanations: dict[str, str | None]


class CompareBackendsResponse(BaseModel):
    batch_id: str
    sentences: list[ComparisonEntry]


# ---------------------------------------------------------------------------
# Dependency helpers
# ---------------------------------------------------------------------------


async def _get_annotation_count(session: AsyncSession) -> int:
    result = await session.execute(select(func.count(Annotation.id)))
    return result.scalar() or 0


async def _select_unannotated_sentences(
    session: AsyncSession, source_id: str | None, limit: int
) -> list[Sentence]:
    """Return sentences that have zero annotations, optionally filtered by source."""
    subq = select(Annotation.sentence_id).distinct().subquery()
    stmt = select(Sentence).where(Sentence.id.not_in(select(subq.c.sentence_id)))
    if source_id:
        stmt = stmt.where(Sentence.source_file_id == source_id)
    stmt = stmt.limit(limit)
    result = await session.execute(stmt)
    return list(result.scalars().all())


# ---------------------------------------------------------------------------
# 1. POST /  — Submit annotations
# ---------------------------------------------------------------------------


@annotation_router.post("/", response_model=SubmitAnnotationsResponse)
async def submit_annotations(
    body: SubmitAnnotationsRequest,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Submit one or more user annotations on sentences.

    Creates an ``Annotation`` record for each entry, then returns the count
    of records just saved along with the total annotations in the database.
    """
    saved = 0
    for item in body.annotations:
        annotation = Annotation(
            id=str(uuid.uuid4()),
            sentence_id=item.sentence_id,
            label=item.label,
            batch_id=item.batch_id,
            reason_category=item.reason_category,
        )
        session.add(annotation)
        saved += 1

    await session.commit()

    total = await _get_annotation_count(session)

    return {
        "saved_count": saved,
        "total_annotations": total,
    }


# ---------------------------------------------------------------------------
# 2. GET /  — Get annotation history
# ---------------------------------------------------------------------------


@annotation_router.get("/", response_model=PaginatedAnnotationsResponse)
async def get_annotation_history(
    source_id: str | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return paginated annotation history, optionally filtered by source file.

    Each result includes the annotated sentence's text for context.
    """
    # Build the base query
    base_stmt = select(Annotation)

    if source_id:
        # Filter annotations whose sentence belongs to *source_id*
        base_stmt = (
            base_stmt.join(Sentence, Annotation.sentence_id == Sentence.id)
            .where(Sentence.source_file_id == source_id)
        )

    # Total count
    count_stmt = select(func.count()).select_from(base_stmt.subquery())
    count_result = await session.execute(count_stmt)
    total: int = count_result.scalar() or 0

    # Paginated results ordered by most-recent first
    stmt = (
        base_stmt.order_by(Annotation.annotated_at.desc())
        .offset(offset)
        .limit(limit)
    )
    result = await session.execute(stmt)
    annotations: list[Annotation] = list(result.scalars().all())

    items: list[dict[str, Any]] = []
    for ann in annotations:
        # Eager-load the sentence text (lazy relationship won't work outside
        # session scope unless we load it now)
        sentence_stmt = select(Sentence.text).where(Sentence.id == ann.sentence_id)
        sentence_result = await session.execute(sentence_stmt)
        text: str | None = sentence_result.scalar()

        items.append(
            {
                "id": ann.id,
                "sentence_id": ann.sentence_id,
                "sentence_text": text or "",
                "label": ann.label,
                "backend_used": ann.backend_used,
                "backend_score": ann.backend_score,
                "batch_id": ann.batch_id,
                "annotated_at": ann.annotated_at.isoformat(),
            }
        )

    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
    }


# ---------------------------------------------------------------------------
# 3. GET /stats  — Get annotation statistics
# ---------------------------------------------------------------------------


@annotation_router.get("/stats", response_model=AnnotationStatsResponse)
async def get_annotation_stats(
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return aggregate annotation statistics including per-source breakdowns
    and recent active-learning batches."""
    # Global counts
    total_result = await session.execute(
        select(func.count(Annotation.id))
    )
    total_annotated: int = total_result.scalar() or 0

    pos_result = await session.execute(
        select(func.count(Annotation.id)).where(Annotation.label.is_(True))
    )
    total_positive: int = pos_result.scalar() or 0

    neg_result = await session.execute(
        select(func.count(Annotation.id)).where(Annotation.label.is_(False))
    )
    total_negative: int = neg_result.scalar() or 0

    # Per-source breakdown
    by_source: dict[str, dict[str, int]] = {}
    stmt = (
        select(
            Sentence.source_file_id,
            func.count(Annotation.id).label("total"),
            func.count().filter(Annotation.label.is_(True)).label("positive"),
            func.count().filter(Annotation.label.is_(False)).label("negative"),
        )
        .join(Annotation, Sentence.id == Annotation.sentence_id)
        .group_by(Sentence.source_file_id)
    )
    result = await session.execute(stmt)
    for row in result:
        source_id: str = row.source_file_id
        by_source[source_id] = {
            "total": row.total,
            "positive": row.positive,
            "negative": row.negative,
        }

    # Recent batches (distinct batch_ids with counts, most recent first)
    recent_batches: list[dict[str, Any]] = []
    batch_stmt = (
        select(
            Annotation.batch_id,
            func.count(Annotation.id).label("count"),
            func.max(Annotation.annotated_at).label("latest"),
        )
        .where(Annotation.batch_id.isnot(None))
        .group_by(Annotation.batch_id)
        .order_by(func.max(Annotation.annotated_at).desc())
        .limit(20)
    )
    batch_result = await session.execute(batch_stmt)
    for row in batch_result:
        recent_batches.append(
            {
                "batch_id": row.batch_id,
                "annotation_count": row.count,
                "latest_annotation": row.latest.isoformat(),
            }
        )

    return {
        "total_annotated": total_annotated,
        "total_positive": total_positive,
        "total_negative": total_negative,
        "by_source": by_source,
        "recent_batches": recent_batches,
    }


# ---------------------------------------------------------------------------
# 4. POST /active-learning/start  — Start an active learning batch
# ---------------------------------------------------------------------------


@annotation_router.post(
    "/active-learning/start", response_model=ActiveLearningStartResponse
)
async def active_learning_start(
    body: ActiveLearningStartRequest,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Start a new active learning batch.

    1. Selects candidate sentences that have not yet been annotated.
    2. Scores them with the chosen backend.
    3. Returns the top-N results along with a generated ``batch_id`` for
       tracking the batch through submission.
    """
    backend_name = body.backend_name or settings.default_backend
    batch_size = body.batch_size

    try:
        backend = get_backend(backend_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Initialise the backend with existing annotations if it is not ready
    if not backend.is_ready:
        stmt = select(Annotation)
        result = await session.execute(stmt)
        existing: list[dict[str, Any]] = []
        for ann in result.scalars().all():
            existing.append(
                {
                    "sentence_id": ann.sentence_id,
                    "text": "",  # text not needed for initialisation
                    "label": ann.label,
                    "annotated_at": ann.annotated_at,
                }
            )
        await backend.initialize(existing)

    # Pick more sentences than needed so the backend has room to rank
    pool_size = max(batch_size * 3, 50)
    candidates = await _select_unannotated_sentences(
        session, body.source_id, pool_size
    )

    if not candidates:
        raise HTTPException(
            status_code=404,
            detail="No unannotated sentences found matching the given filters.",
        )

    # Score
    sentence_dicts = [{"id": s.id, "text": s.text} for s in candidates]
    scored = await backend.score(sentence_dicts, n_to_score=batch_size)

    batch_id = str(uuid.uuid4())

    # Store the batch_id on a temporary annotation record so we can track it.
    # We create a "pending" annotation for each candidate with batch_id set
    # so that the submit endpoint can match them up.  We set label=None
    # via a sentinel — actually, we will NOT persist these now.  Instead the
    # batch_id is passed back to the frontend and included in the submit call.
    #
    # For tracking, we store a lightweight record in the BackendComparison
    # table with the backend scores but no user_label yet.  These are updated
    # during submission.

    response_candidates: list[dict[str, Any]] = []
    for s in scored:
        response_candidates.append(
            {
                "sentence_id": s.sentence_id,
                "text": s.text,
                "score": round(s.score, 4),
                "explanation": s.explanation,
            }
        )

    return {
        "batch_id": batch_id,
        "backend_name": backend_name,
        "candidates": response_candidates,
    }


# ---------------------------------------------------------------------------
# 5. POST /active-learning/submit  — Submit results from a batch
# ---------------------------------------------------------------------------


@annotation_router.post(
    "/active-learning/submit", response_model=ActiveLearningSubmitResponse
)
async def active_learning_submit(
    body: ActiveLearningSubmitRequest,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Submit user labels from an active learning batch.

    - Saves submitted annotations, tagged with ``batch_id``.
    - Computes precision-at-K (the fraction of the batch labelled "worth
      learning" — ``label=True``).
    - Checks whether the current backend needs retraining and triggers it
      when the annotation count crosses a threshold.
    """
    saved_count = 0
    positive_count = 0

    for item in body.results:
        annotation = Annotation(
            id=str(uuid.uuid4()),
            sentence_id=item.sentence_id,
            label=item.label,
            batch_id=body.batch_id,
        )
        session.add(annotation)
        saved_count += 1
        if item.label:
            positive_count += 1

    await session.commit()

    # Precision at K = fraction of the batch labelled positive
    precision_at_k: float | None = None
    if saved_count > 0:
        precision_at_k = round(positive_count / saved_count, 4)

    # Check whether any backend needs retraining
    backend_needs_retraining = False
    try:
        backend = get_backend(settings.default_backend)
        if backend.needs_retraining():
            # Gather all annotations and re-initialise
            stmt = select(Annotation)
            result = await session.execute(stmt)
            all_annotations: list[dict[str, Any]] = []
            for ann in result.scalars().all():
                # Fetch sentence text for the annotation
                text_stmt = select(Sentence.text).where(
                    Sentence.id == ann.sentence_id
                )
                text_result = await session.execute(text_stmt)
                text: str | None = text_result.scalar()
                all_annotations.append(
                    {
                        "sentence_id": ann.sentence_id,
                        "text": text or "",
                        "label": ann.label,
                        "annotated_at": ann.annotated_at,
                    }
                )
            await backend.initialize(all_annotations)
            backend_needs_retraining = True
    except ValueError:
        # Backend not found — not a reason to fail the submission
        pass

    return {
        "saved_count": saved_count,
        "precision_at_k": precision_at_k,
        "backend_needs_retraining": backend_needs_retraining,
    }


# ---------------------------------------------------------------------------
# 6. GET /active-learning/batch/{batch_id}  — Get batch results
# ---------------------------------------------------------------------------


@annotation_router.get(
    "/active-learning/batch/{batch_id}", response_model=BatchDetailResponse
)
async def get_batch_details(
    batch_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return the annotations and scores associated with a specific batch."""
    stmt = (
        select(Annotation)
        .where(Annotation.batch_id == batch_id)
        .order_by(Annotation.annotated_at)
    )
    result = await session.execute(stmt)
    annotations: list[Annotation] = list(result.scalars().all())

    if not annotations:
        raise HTTPException(
            status_code=404,
            detail=f"No annotations found for batch_id={batch_id!r}",
        )

    items: list[dict[str, Any]] = []
    backend_name: str | None = None

    for ann in annotations:
        if ann.backend_used and not backend_name:
            backend_name = ann.backend_used

        text_stmt = select(Sentence.text).where(Sentence.id == ann.sentence_id)
        text_result = await session.execute(text_stmt)
        text: str | None = text_result.scalar()

        items.append(
            {
                "sentence_id": ann.sentence_id,
                "sentence_text": text or "",
                "label": ann.label,
                "score": ann.backend_score,
                "explanation": None,  # not stored on Annotation directly
            }
        )

    return {
        "batch_id": batch_id,
        "backend_name": backend_name,
        "annotations": items,
    }


# ---------------------------------------------------------------------------
# 7. POST /active-learning/compare  — Compare backends on the same batch
# ---------------------------------------------------------------------------


@annotation_router.post(
    "/active-learning/compare", response_model=CompareBackendsResponse
)
async def compare_backends(
    body: CompareBackendsRequest,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Score the same set of unannotated sentences with multiple backends and
    return a side-by-side comparison.

    A ``BackendComparison`` record is persisted for each sentence so that the
    comparison data can be referenced later.
    """
    if not body.backends:
        raise HTTPException(
            status_code=400, detail="At least one backend must be specified."
        )

    # Collect available backends
    backends_dict: dict[str, Any] = {}
    for name in body.backends:
        try:
            backends_dict[name] = get_backend(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # Pool of unannotated sentences
    pool_size = max(body.batch_size * len(body.backends), 50)
    candidates = await _select_unannotated_sentences(
        session, body.source_id, pool_size
    )

    if not candidates:
        raise HTTPException(
            status_code=404,
            detail="No unannotated sentences found matching the given filters.",
        )

    sentence_dicts = [{"id": s.id, "text": s.text} for s in candidates]
    candidate_by_id = {s.id: s for s in candidates}

    # Initialise backends that aren't ready
    for name, backend in backends_dict.items():
        if not backend.is_ready:
            stmt = select(Annotation)
            result = await session.execute(stmt)
            existing: list[dict[str, Any]] = []
            for ann in result.scalars().all():
                existing.append(
                    {
                        "sentence_id": ann.sentence_id,
                        "text": "",
                        "label": ann.label,
                        "annotated_at": ann.annotated_at,
                    }
                )
            await backend.initialize(existing)

    # Score with each backend
    batch_id = str(uuid.uuid4())

    all_scores: dict[str, dict[str, dict[str, Any]]] = {}
    # all_scores[backend_name][sentence_id] = {"score": ..., "explanation": ...}

    for name, backend in backends_dict.items():
        scored = await backend.score(
            sentence_dicts, n_to_score=body.batch_size
        )
        all_scores[name] = {}
        for s in scored:
            all_scores[name][s.sentence_id] = {
                "score": round(s.score, 4),
                "explanation": s.explanation,
            }

    # Build comparison entries and persist BackendComparison records
    comparison_entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # Collect all unique sentence_ids across backends
    for backend_name_scores in all_scores.values():
        seen_ids.update(backend_name_scores.keys())

    backend_names = list(all_scores.keys())

    for sent_id in seen_ids:
        scores_for_sent: dict[str, float | None] = {}
        explanations_for_sent: dict[str, str | None] = {}
        for name in body.backends:
            info = all_scores.get(name, {}).get(sent_id)
            scores_for_sent[name] = info["score"] if info else None
            explanations_for_sent[name] = info["explanation"] if info else None

        sentence = candidate_by_id.get(sent_id)
        text = sentence.text if sentence else ""

        comparison_entries.append(
            {
                "sentence_id": sent_id,
                "text": text,
                "scores": scores_for_sent,
                "explanations": explanations_for_sent,
            }
        )

        # Persist BackendComparison records (normalized: one row per sentence per backend)
        for sent_id in seen_ids:
            for name in body.backends:
                info = all_scores.get(name, {}).get(sent_id)
                if info is None:
                    continue
                bc = BackendComparison(
                    id=str(uuid.uuid4()),
                    sentence_id=sent_id,
                    batch_id=batch_id,
                    backend_name=name,
                    score=info["score"],
                    explanation=info["explanation"],
                )
                session.add(bc)

    await session.commit()

    return {
        "batch_id": batch_id,
        "sentences": comparison_entries,
    }
