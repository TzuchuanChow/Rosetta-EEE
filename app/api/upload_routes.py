"""FastAPI router for subtitle file upload and management.

Handles uploading, listing, inspecting, and deleting subtitle source files
along with their parsed sentences.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.database import get_db
from app.models.annotation import Annotation
from app.models.sentence import Sentence, SourceFile
from app.services.subtitle_parser import SubtitleParser, supported_formats

logger = logging.getLogger(__name__)

upload_router = APIRouter()

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class UploadResponse(BaseModel):
    """Response returned after a successful subtitle file upload."""

    source_file_id: str
    sentence_count: int
    format: str
    stats: dict = Field(
        default_factory=lambda: {
            "total_events": 0,
            "filtered_count": 0,
            "merged_count": 0,
            "sound_effect_count": 0,
            "exact_deduped": 0,
            "near_deduped": 0,
        }
    )


class SourceFileItem(BaseModel):
    """Summary of a single uploaded source file."""

    id: str
    filename: str
    title: str | None
    media_type: str
    sentence_count: int
    uploaded_at: str

    model_config = {"from_attributes": True}


class SourceFileListResponse(BaseModel):
    """Wrapper for the list of uploaded source files."""

    source_files: list[SourceFileItem]
    total: int


class AnnotationStats(BaseModel):
    """Annotation statistics for a source file."""

    total_sentences: int
    annotated_count: int
    positive_count: int  # annotated as "worth learning"


class SourceFileDetailResponse(BaseModel):
    """Detailed information about a single source file."""

    id: str
    filename: str
    file_path: str
    media_type: str
    title: str | None
    language: str
    episode_number: int | None
    season_number: int | None
    uploaded_at: str
    sentence_count: int
    annotation_stats: AnnotationStats

    model_config = {"from_attributes": True}


class SentenceItem(BaseModel):
    """A single sentence with its annotation status."""

    id: str
    index: int
    text: str
    clean_text: str | None
    start_ms: int
    end_ms: int
    duration_ms: int | None
    annotated: bool = False
    annotation_label: bool | None = None  # True = worth learning, False = not

    model_config = {"from_attributes": True}


class PaginatedSentencesResponse(BaseModel):
    """Paginated list of sentences for a source file."""

    sentences: list[SentenceItem]
    total: int
    offset: int
    limit: int


class DeleteResponse(BaseModel):
    """Response returned after deleting a source file."""

    message: str
    source_file_id: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _get_source_file_or_404(
    source_id: str, db: AsyncSession
) -> SourceFile:
    """Fetch a SourceFile by ID or raise HTTP 404."""
    result = await db.execute(
        select(SourceFile).where(SourceFile.id == source_id)
    )
    source_file = result.scalar_one_or_none()
    if source_file is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Source file with id '{source_id}' not found",
        )
    return source_file


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@upload_router.post(
    "/",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a subtitle file",
)
async def upload_subtitle_file(
    file: UploadFile = File(...),
    media_type: str = Form(...),
    title: str | None = Form(None),
    language: str = Form("en"),
    episode_number: int | None = Form(None),
    season_number: int | None = Form(None),
    db: AsyncSession = Depends(get_db),
) -> UploadResponse:
    """Upload a subtitle file, parse it, and store sentences in the database.

    Accepted formats: SRT, VTT, ASS, SSA.
    """
    # Validate file extension
    ext = Path(file.filename or "unknown.srt").suffix.lower()
    allowed = supported_formats()
    if ext not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file format '{ext}'. "
                f"Supported formats: {', '.join(allowed)}"
            ),
        )

    # Read file content
    file_content = await file.read()

    if not file_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    # Ensure subtitle directory exists
    subtitle_dir = Path(settings.subtitle_dir)
    subtitle_dir.mkdir(parents=True, exist_ok=True)

    # Generate unique filename and save
    file_id = str(uuid.uuid4())
    saved_filename = f"{file_id}_{file.filename}"
    saved_path = subtitle_dir / saved_filename

    try:
        saved_path.write_bytes(file_content)
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file: {exc}",
        ) from exc

    # Parse the subtitle file
    parser = SubtitleParser()
    try:
        parse_result = parser.parse_file(str(saved_path))
    except Exception as exc:
        # Clean up the saved file on parse failure
        _remove_file_safe(saved_path)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse subtitle file: {exc}",
        ) from exc

    # Create SourceFile record
    source_file = SourceFile(
        id=file_id,
        filename=file.filename or "untitled",
        file_path=str(saved_path),
        media_type=media_type,
        title=title,
        language=language,
        episode_number=episode_number,
        season_number=season_number,
        sentence_count=len(parse_result.sentences),
    )
    db.add(source_file)

    # Create Sentence records
    for parsed in parse_result.sentences:
        sentence = Sentence(
            source_file_id=file_id,
            text=parsed.text,
            clean_text=parsed.clean_text,
            start_ms=parsed.start_ms,
            end_ms=parsed.end_ms,
            duration_ms=parsed.end_ms - parsed.start_ms,
            index=parsed.index,
            language=language,
            metadata_json=json.dumps(parsed.metadata)
            if parsed.metadata
            else None,
        )
        db.add(sentence)

    await db.commit()

    # Near-duplicate detection: compute embeddings and flag cross-file duplicates
    near_deduped = 0
    try:
        from app.services.feature_extractor import FeatureExtractor
        import json as _json
        import numpy as np

        extractor = FeatureExtractor()

        fetch_stmt = select(Sentence).where(
            Sentence.source_file_id == file_id
        ).order_by(Sentence.index)
        fetch_result = await db.execute(fetch_stmt)
        db_sentences: list[Sentence] = list(fetch_result.scalars().all())

        if db_sentences:
            texts = [s.text for s in db_sentences]
            embeddings = extractor.compute_embeddings(texts)

            # Cross-file near-duplicate check
            existing_stmt = select(Sentence).where(
                Sentence.source_file_id != file_id
            )
            existing_result = await db.execute(existing_stmt)
            existing_sentences: list[Sentence] = list(existing_result.scalars().all())

            if existing_sentences:
                existing_texts = [s.text for s in existing_sentences]
                existing_embs = extractor.compute_embeddings(existing_texts)

                for i, (sid, emb) in enumerate(zip([s.id for s in db_sentences], embeddings)):
                    emb_arr = np.asarray(emb, dtype=np.float64)
                    emb_norm = np.linalg.norm(emb_arr)
                    if emb_norm == 0:
                        continue
                    emb_unit = emb_arr / emb_norm

                    for j, existing_emb in enumerate(existing_embs):
                        existing_arr = np.asarray(existing_emb, dtype=np.float64)
                        existing_norm = np.linalg.norm(existing_arr)
                        if existing_norm == 0:
                            continue
                        similarity = float(
                            np.dot(emb_unit, existing_arr / existing_norm)
                        )
                        if similarity > 0.95:
                            db_sentences[i].duplicate_of = existing_sentences[j].id
                            db_sentences[i].is_filtered = True
                            near_deduped += 1
                            break

            # Store embeddings
            for s, emb in zip(db_sentences, embeddings):
                s.embedding_json = _json.dumps(emb)

        await db.commit()
    except Exception:
        logger.warning(
            "Near-duplicate detection failed (non-fatal)", exc_info=True
        )

    logger.info(
        "Uploaded '%s' (id=%s): %d sentences parsed",
        file.filename,
        file_id,
        len(parse_result.sentences),
    )

    return UploadResponse(
        source_file_id=file_id,
        sentence_count=len(parse_result.sentences),
        format=parse_result.source_format,
        stats={
            "total_events": parse_result.total_events,
            "filtered_count": parse_result.filtered_count,
            "merged_count": parse_result.merged_count,
            "sound_effect_count": parse_result.sound_effect_count,
            "exact_deduped": parse_result.exact_deduped,
            "near_deduped": near_deduped,
        },
    )


@upload_router.get(
    "/",
    response_model=SourceFileListResponse,
    summary="List all uploaded source files",
)
async def list_source_files(
    db: AsyncSession = Depends(get_db),
) -> SourceFileListResponse:
    """Return a list of all uploaded source files ordered by upload date
    (most recent first)."""
    result = await db.execute(
        select(SourceFile).order_by(SourceFile.uploaded_at.desc())
    )
    source_files = result.scalars().all()

    items = [
        SourceFileItem(
            id=sf.id,
            filename=sf.filename,
            title=sf.title,
            media_type=sf.media_type,
            sentence_count=sf.sentence_count,
            uploaded_at=sf.uploaded_at.isoformat(),
        )
        for sf in source_files
    ]

    return SourceFileListResponse(
        source_files=items,
        total=len(items),
    )


@upload_router.get(
    "/{source_id}",
    response_model=SourceFileDetailResponse,
    summary="Get details of a source file",
)
async def get_source_file(
    source_id: str,
    db: AsyncSession = Depends(get_db),
) -> SourceFileDetailResponse:
    """Return detailed information about a source file, including annotation
    statistics."""
    source_file = await _get_source_file_or_404(source_id, db)

    # Gather annotation stats
    annotated_count_result = await db.execute(
        select(func.count(Annotation.id)).where(
            Annotation.sentence_id.in_(
                select(Sentence.id).where(
                    Sentence.source_file_id == source_id
                )
            )
        )
    )
    annotated_count = annotated_count_result.scalar() or 0

    positive_count_result = await db.execute(
        select(func.count(Annotation.id)).where(
            Annotation.label.is_(True),
            Annotation.sentence_id.in_(
                select(Sentence.id).where(
                    Sentence.source_file_id == source_id
                )
            ),
        )
    )
    positive_count = positive_count_result.scalar() or 0

    return SourceFileDetailResponse(
        id=source_file.id,
        filename=source_file.filename,
        file_path=source_file.file_path,
        media_type=source_file.media_type,
        title=source_file.title,
        language=source_file.language,
        episode_number=source_file.episode_number,
        season_number=source_file.season_number,
        uploaded_at=source_file.uploaded_at.isoformat(),
        sentence_count=source_file.sentence_count,
        annotation_stats=AnnotationStats(
            total_sentences=source_file.sentence_count,
            annotated_count=annotated_count,
            positive_count=positive_count,
        ),
    )


@upload_router.get(
    "/{source_id}/sentences",
    response_model=PaginatedSentencesResponse,
    summary="Get sentences from a source file",
)
async def get_source_sentences(
    source_id: str,
    offset: int = 0,
    limit: int = 50,
    annotated_only: bool = False,
    db: AsyncSession = Depends(get_db),
) -> PaginatedSentencesResponse:
    """Return paginated sentences for a source file, optionally filtered to
    only annotated sentences."""
    # Ensure the source file exists
    await _get_source_file_or_404(source_id, db)

    # Base query – all sentences for this source
    base_query = (
        select(Sentence)
        .where(Sentence.source_file_id == source_id)
        .order_by(Sentence.index)
    )

    # If filtering to annotated-only, join through Annotation subquery
    if annotated_only:
        annotated_ids_subq = (
            select(Annotation.sentence_id)
            .where(
                Annotation.sentence_id.in_(
                    select(Sentence.id).where(
                        Sentence.source_file_id == source_id
                    )
                )
            )
            .subquery()
        )
        base_query = base_query.where(
            Sentence.id.in_(select(annotated_ids_subq))
        )

    # Get total count
    count_query = select(func.count()).select_from(base_query.subquery())
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # Get paginated results
    paginated_query = base_query.offset(offset).limit(limit)
    result = await db.execute(paginated_query)
    sentences = result.scalars().all()

    # For each sentence, check if it has an annotation
    sentence_ids = [s.id for s in sentences]
    annotation_map: dict[str, Annotation] = {}
    if sentence_ids:
        ann_result = await db.execute(
            select(Annotation).where(Annotation.sentence_id.in_(sentence_ids))
        )
        for ann in ann_result.scalars().all():
            # Keep the first annotation per sentence (there should usually
            # only be one, but just in case)
            if ann.sentence_id not in annotation_map:
                annotation_map[ann.sentence_id] = ann

    items: list[SentenceItem] = []
    for s in sentences:
        ann = annotation_map.get(s.id)
        items.append(
            SentenceItem(
                id=s.id,
                index=s.index,
                text=s.text,
                clean_text=s.clean_text,
                start_ms=s.start_ms,
                end_ms=s.end_ms,
                duration_ms=s.duration_ms,
                annotated=ann is not None,
                annotation_label=ann.label if ann else None,
            )
        )

    return PaginatedSentencesResponse(
        sentences=items,
        total=total,
        offset=offset,
        limit=limit,
    )


@upload_router.delete(
    "/{source_id}",
    response_model=DeleteResponse,
    summary="Delete a source file and its sentences",
)
async def delete_source_file(
    source_id: str,
    db: AsyncSession = Depends(get_db),
) -> DeleteResponse:
    """Delete a source file, its parsed sentences, and the associated file on
    disk."""
    source_file = await _get_source_file_or_404(source_id, db)

    file_path = source_file.file_path

    # Delete from database (cascade handles sentences, annotations, translations)
    await db.delete(source_file)
    await db.commit()

    # Remove from filesystem
    _remove_file_safe(Path(file_path))

    logger.info("Deleted source file '%s' (id=%s)", source_file.filename, source_id)

    return DeleteResponse(
        message="Source file and all associated data deleted successfully",
        source_file_id=source_id,
    )


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _remove_file_safe(file_path: Path) -> None:
    """Remove a file from disk, ignoring errors if it does not exist."""
    try:
        if file_path.exists():
            os.remove(file_path)
    except OSError as exc:
        logger.warning("Failed to remove file %s: %s", file_path, exc)


# ---------------------------------------------------------------------------
# YouTube / Bilibili import
# ---------------------------------------------------------------------------


class YouTubeImportRequest(BaseModel):
    """Request to import subtitles from a YouTube or Bilibili URL."""

    url: str
    languages: list[str] = ["en"]
    download_video: bool = False


class YouTubeImportResponse(BaseModel):
    """Response after importing subtitles from a video URL."""

    title: str
    video_path: str | None = None
    subtitle_files: list[dict]
    metadata: dict
    source_file_ids: list[str] = []


@upload_router.post(
    "/youtube",
    response_model=YouTubeImportResponse,
    summary="Import subtitles from YouTube or Bilibili",
)
async def import_from_youtube(
    req: YouTubeImportRequest,
    db: AsyncSession = Depends(get_db),
) -> YouTubeImportResponse:
    """Download and import subtitles from a YouTube or Bilibili video URL."""
    from app.services.youtube_importer import YouTubeImporter
    from app.services.subtitle_parser import SubtitleParser

    importer = YouTubeImporter(output_dir=settings.subtitle_dir)

    try:
        result = await importer.import_subtitles(
            url=req.url,
            languages=req.languages,
            download_video=req.download_video,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to import from URL: {exc}",
        ) from exc

    # Parse each downloaded subtitle file and create SourceFile + Sentence records
    parser = SubtitleParser()
    source_file_ids: list[str] = []

    for sub in result.get("subtitle_files", []):
        sub_path = Path(sub["path"])
        if not sub_path.exists():
            continue

        try:
            parse_result = parser.parse_file(sub_path)
        except Exception:
            # Skip subtitle files that fail to parse (e.g., auto-generated
            # YouTube captions that are just timestamps). The file is valid
            # but doesn't contain parseable dialog.
            continue

        source_file = SourceFile(
            filename=sub_path.name,
            file_path=str(sub_path),
            media_type="youtube",
            title=result.get("title"),
            language=sub.get("language", "en"),
            sentence_count=len(parse_result.sentences),
        )
        db.add(source_file)

        for parsed in parse_result.sentences:
            sentence = Sentence(
                source_file_id=source_file.id,
                text=parsed.text,
                clean_text=parsed.clean_text,
                start_ms=parsed.start_ms,
                end_ms=parsed.end_ms,
                duration_ms=parsed.end_ms - parsed.start_ms,
                index=parsed.index,
                language=sub.get("language", "en"),
                metadata_json=json.dumps(parsed.metadata) if parsed.metadata else None,
            )
            db.add(sentence)

        source_file_ids.append(source_file.id)

    await db.commit()

    return YouTubeImportResponse(
        title=result.get("title", "Unknown"),
        video_path=result.get("video_path"),
        subtitle_files=result.get("subtitle_files", []),
        metadata=result.get("metadata", {}),
        source_file_ids=source_file_ids,
    )
