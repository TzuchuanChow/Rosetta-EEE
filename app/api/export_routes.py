"""FastAPI router for exporting selected sentences to CSV, JSON, and Anki decks."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.database import get_db
from app.models.annotation import Annotation
from app.models.sentence import ExtractedAudio, Sentence, Translation
from app.services.export_service import ExportService

export_router = APIRouter(prefix="/api/export")


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class ExportRequest(BaseModel):
    """Request body for starting an export."""

    sentence_ids: list[str] | None = None
    formats: list[str] = ["csv"]
    target_languages: list[str] | None = None
    deck_name: str | None = None


class ExportResponse(BaseModel):
    """Response returned after a successful export."""

    exports: dict[str, str]  # format -> download_url


class ExportHistoryItem(BaseModel):
    """Metadata for a single exported file."""

    filename: str
    format: str
    size_bytes: int
    created_at: str


class ExportHistoryResponse(BaseModel):
    """Response for listing past exports."""

    exports: list[ExportHistoryItem]


class PreviewSentence(BaseModel):
    """A single sentence in the preview response."""

    id: str
    text: str
    source: str
    score: float | None
    translations: dict[str, str]


class PreviewResponse(BaseModel):
    """Response for previewing what would be exported."""

    count: int
    sample: list[PreviewSentence]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ensure_export_dir() -> Path:
    """Create and return the export directory path."""
    path = settings.export_dir
    path.mkdir(parents=True, exist_ok=True)
    return path


def _format_from_filename(filename: str) -> str:
    """Infer the export format from a filename extension."""
    stem = Path(filename).stem  # e.g. "export_csv_abc123"
    # Extract format from stem: everything after the last underscore that
    # starts with a letter.
    name = Path(filename).stem
    if name.endswith(".csv") or filename.endswith(".csv"):
        return "csv"
    if name.endswith(".json") or filename.endswith(".json"):
        return "json"
    if name.endswith(".apkg") or filename.endswith(".apkg"):
        return "anki"
    # Fallback: check the actual extension
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".json":
        return "json"
    if suffix == ".apkg":
        return "anki"
    return "unknown"


async def _fetch_sentences_with_data(
    session: AsyncSession,
    sentence_ids: list[str] | None = None,
    positive_only: bool = False,
    source_id: str | None = None,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    """Fetch sentences along with translations, audio paths, and annotation data.

    Args:
        session: Database session.
        sentence_ids: If provided, fetch only these sentence IDs.
        positive_only: If True, only return sentences with at least one positive
            annotation (label=True in the annotations table from models/annotation.py).
        source_id: If provided, filter by source file.
        min_score: If provided, filter sentences whose backend_score >= min_score.

    Returns:
        List of sentence dicts ready for export.
    """
    # Base query joining Sentence with its SourceFile
    stmt = select(Sentence)

    if sentence_ids is not None:
        stmt = stmt.where(Sentence.id.in_(sentence_ids))

    if positive_only:
        # Only sentences that have at least one annotation with label=True
        positive_subq = (
            select(Annotation.sentence_id)
            .where(Annotation.label.is_(True))
            .distinct()
            .subquery()
        )
        stmt = stmt.where(Sentence.id.in_(select(positive_subq.c.sentence_id)))

    if min_score is not None:
        # Filter by the highest backend_score on the sentence's annotations
        # Use a subquery to get sentences with any annotation score >= min_score
        score_subq = (
            select(Annotation.sentence_id)
            .where(Annotation.backend_score >= min_score)
            .distinct()
            .subquery()
        )
        stmt = stmt.where(Sentence.id.in_(select(score_subq.c.sentence_id)))

    if source_id is not None:
        stmt = stmt.where(Sentence.source_file_id == source_id)

    result = await session.execute(stmt)
    sentences: list[Sentence] = list(result.scalars().all())

    if not sentences:
        return []

    sentence_ids_list = [s.id for s in sentences]

    # Fetch translations for all matching sentences
    translations_stmt = select(Translation).where(
        Translation.sentence_id.in_(sentence_ids_list)
    )
    translations_result = await session.execute(translations_stmt)
    all_translations: list[Translation] = list(translations_result.scalars().all())

    # Group translations by sentence_id
    translations_by_sentence: dict[str, dict[str, str]] = {}
    for t in all_translations:
        translations_by_sentence.setdefault(t.sentence_id, {})[t.language] = (
            t.translated_text
        )

    # Fetch audio paths
    audio_stmt = select(ExtractedAudio).where(
        ExtractedAudio.sentence_id.in_(sentence_ids_list)
    )
    audio_result = await session.execute(audio_stmt)
    all_audio: list[ExtractedAudio] = list(audio_result.scalars().all())
    audio_by_sentence: dict[str, str] = {
        a.sentence_id: a.audio_path for a in all_audio
    }

    # Fetch backend scores (highest per sentence)
    score_stmt = (
        select(
            Annotation.sentence_id,
            Annotation.backend_score,
        )
        .where(
            Annotation.sentence_id.in_(sentence_ids_list),
            Annotation.backend_score.isnot(None),
        )
    )
    score_result = await session.execute(score_stmt)
    scores_by_sentence: dict[str, float] = {}
    for row in score_result:
        sid, score = row.sentence_id, row.backend_score
        if sid not in scores_by_sentence or (score is not None and score > scores_by_sentence[sid]):
            scores_by_sentence[sid] = score

    # Build output dicts
    output: list[dict[str, Any]] = []
    for s in sentences:
        entry: dict[str, Any] = {
            "id": s.id,
            "text": s.text,
            "source": s.source_file_id,
            "source_file": s.source_file_id,
            "start_ms": s.start_ms,
            "end_ms": s.end_ms,
            "score": scores_by_sentence.get(s.id),
            "translations": translations_by_sentence.get(s.id, {}),
            "audio_path": audio_by_sentence.get(s.id),
            "annotations": [],  # not loaded for export — use the labels route if needed
        }
        output.append(entry)

    return output


# ---------------------------------------------------------------------------
# 1. POST /  — Export selected sentences
# ---------------------------------------------------------------------------


@export_router.post("/", response_model=ExportResponse)
async def export_sentences(
    body: ExportRequest,
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Export selected sentences to the requested formats.

    If ``sentence_ids`` is null, all positively annotated sentences are exported.
    The ``target_languages`` list controls which translations appear in the
    export (only relevant for Anki and CSV formats).

    Returns a mapping of format name to download URL.
    """
    export_dir = _ensure_export_dir()

    # Determine which sentences to export
    positive_only = body.sentence_ids is None
    sentences = await _fetch_sentences_with_data(
        session,
        sentence_ids=body.sentence_ids,
        positive_only=positive_only,
    )

    if not sentences:
        raise HTTPException(
            status_code=404,
            detail="No sentences found matching the given criteria.",
        )

    # Generate a unique run ID so filenames don't collide
    run_id = uuid.uuid4().hex[:8]

    service = ExportService()
    exports: dict[str, Path] = await service.export_all(
        sentences,
        output_dir=export_dir,
        formats=body.formats,
        deck_name=body.deck_name or "English Learning",
        target_languages=body.target_languages,
    )

    # Build download URLs
    download_urls: dict[str, str] = {}
    for fmt, file_path in exports.items():
        # Rename to include run_id for uniqueness
        stem = file_path.stem
        suffix = file_path.suffix
        new_name = f"{stem}_{run_id}{suffix}"
        new_path = file_path.with_name(new_name)
        if new_path != file_path:
            file_path.rename(new_path)
        download_urls[fmt] = f"/api/export/download/{new_name}"

    return {"exports": download_urls}


# ---------------------------------------------------------------------------
# 2. GET /download/{filename}  — Download an exported file
# ---------------------------------------------------------------------------


@export_router.get("/download/{filename}")
async def download_export(filename: str) -> FileResponse:
    """Serve a previously exported file for download.

    The file is streamed directly from the exports directory.
    """
    export_dir = _ensure_export_dir()
    file_path = export_dir / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"File {filename!r} not found.",
        )

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Path {filename!r} is not a file.",
        )

    # Determine media type from extension
    suffix = file_path.suffix.lower()
    media_type_map = {
        ".csv": "text/csv",
        ".json": "application/json",
        ".apkg": "application/octet-stream",
    }
    media_type = media_type_map.get(suffix, "application/octet-stream")

    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=filename,
    )


# ---------------------------------------------------------------------------
# 3. GET /history  — List previous exports
# ---------------------------------------------------------------------------


@export_router.get("/history", response_model=ExportHistoryResponse)
async def list_export_history() -> dict[str, Any]:
    """Return a list of all exported files with timestamps and sizes."""
    export_dir = _ensure_export_dir()

    items: list[dict[str, Any]] = []
    try:
        for entry in sorted(
            export_dir.iterdir(),
            key=lambda e: e.stat().st_mtime,
            reverse=True,
        ):
            if not entry.is_file():
                continue
            stat = entry.stat()
            items.append(
                {
                    "filename": entry.name,
                    "format": _format_from_filename(entry.name),
                    "size_bytes": stat.st_size,
                    "created_at": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(),
                }
            )
    except FileNotFoundError:
        # Directory doesn't exist yet — return empty list
        pass

    return {"exports": items}


# ---------------------------------------------------------------------------
# 4. GET /preview  — Preview what would be exported
# ---------------------------------------------------------------------------


@export_router.get("/preview", response_model=PreviewResponse)
async def preview_export(
    source_id: str | None = Query(None),
    min_score: float | None = Query(None),
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Preview the sentences that would be exported.

    Optionally filter by ``source_id`` and ``min_score`` (minimum backend score).
    Returns the total count and a sample of up to 10 sentences.
    """
    sentences = await _fetch_sentences_with_data(
        session,
        positive_only=True,
        source_id=source_id,
        min_score=min_score,
    )

    count = len(sentences)

    # Build sample (up to 10)
    sample: list[dict[str, Any]] = []
    for s in sentences[:10]:
        sample.append(
            {
                "id": s["id"],
                "text": s["text"],
                "source": s.get("source", ""),
                "score": s.get("score"),
                "translations": s.get("translations", {}),
            }
        )

    return {"count": count, "sample": sample}
