"""FastAPI router for audio extraction, playback, and translation+TTS.

Endpoints:
    POST /api/audio/extract          — Extract audio clips for sentences
    POST /api/audio/stitch           — Stitch audio clips together
    GET  /api/audio/{sentence_id}    — Stream audio for a sentence
    GET  /api/audio/sources          — List available audio/video source files
    POST /api/audio/sources          — Register a new audio/video source file
    POST /api/audio/translate-and-speak — Translate & generate TTS
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.database import get_db
from app.models.sentence import ExtractedAudio, Sentence, SourceFile, Translation
from app.services.audio_extractor import AudioExtractor, get_audio_duration, is_valid_media
from app.services.translator import TranslatorService

logger = logging.getLogger(__name__)

audio_router = APIRouter()


# ---------------------------------------------------------------------------
# AudioExtractor singleton – created once with project settings
# ---------------------------------------------------------------------------

_extractor: AudioExtractor | None = None


def _get_extractor() -> AudioExtractor:
    """Return a cached ``AudioExtractor`` configured from project settings."""
    global _extractor
    if _extractor is None:
        _extractor = AudioExtractor(
            ffmpeg_path=settings.ffmpeg_path,
            padding_ms=settings.audio_padding_ms,
            silence_gap_ms=settings.silence_gap_ms,
        )
    return _extractor


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class ExtractRequest(BaseModel):
    """Request to extract audio clips for one or more sentences."""

    sentence_ids: list[str]
    source_audio_path: str | None = None


class ClipInfo(BaseModel):
    """Information about a single extracted audio clip."""

    sentence_id: str
    audio_path: str
    duration_ms: int


class ExtractResponse(BaseModel):
    """Response after extracting audio clips."""

    clips: list[ClipInfo]


class StitchRequest(BaseModel):
    """Request to stitch multiple audio clips together."""

    sentence_ids: list[str]
    output_name: str | None = None


class StitchResponse(BaseModel):
    """Response after stitching audio clips."""

    output_path: str
    total_duration_ms: float
    clip_count: int


class AudioSourceItem(BaseModel):
    """Summary of an available media source file on disk."""

    path: str
    filename: str
    duration_ms: float


class AudioSourcesResponse(BaseModel):
    """Wrapper for the list of available audio/video source files."""

    sources: list[AudioSourceItem]
    total: int


class RegisterSourceResponse(BaseModel):
    """Response after registering a new audio/video source file."""

    source_id: str
    filename: str
    file_path: str
    duration_ms: float


class TranslateAndSpeakRequest(BaseModel):
    """Request to translate sentences and generate TTS audio."""

    sentence_ids: list[str]
    target_languages: list[str]


class TranslationResult(BaseModel):
    """A single translation + TTS result for one language."""

    text: str
    audio_path: str


class SentenceTranslationResult(BaseModel):
    """Translation results for a single sentence across languages."""

    sentence_id: str
    original_text: str | None = None
    original_audio_path: str | None = None
    translations: dict[str, TranslationResult]


class TranslateAndSpeakResponse(BaseModel):
    """Response after translating and generating TTS."""

    results: list[SentenceTranslationResult]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


async def _get_sentence_or_404(
    sentence_id: str, db: AsyncSession
) -> Sentence:
    """Fetch a ``Sentence`` by ID or raise HTTP 404."""
    result = await db.execute(
        select(Sentence).where(Sentence.id == sentence_id)
    )
    sentence = result.scalar_one_or_none()
    if sentence is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sentence with id '{sentence_id}' not found",
        )
    return sentence


async def _get_source_file_or_404(
    source_id: str, db: AsyncSession
) -> SourceFile:
    """Fetch a ``SourceFile`` by ID or raise HTTP 404."""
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


async def _resolve_source_audio_path(
    sentences: list[Sentence],
    explicit_path: str | None,
) -> str:
    """Determine the source audio/video path for extraction.

    When *explicit_path* is provided it takes precedence.  Otherwise the
    method walks through the sentences and returns the ``file_path`` from
    the first sentence's ``SourceFile`` that has a valid audio/video file
    on disk.  When none can be resolved a 400 error is raised.
    """
    if explicit_path:
        path = Path(explicit_path)
        if not path.exists():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Provided source_audio_path does not exist: {explicit_path}",
            )
        if not is_valid_media(path):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Provided source_audio_path is not a valid media file: {explicit_path}",
            )
        return str(path)

    # Attempt to deduce the path from sentence source file records
    for sentence in sentences:
        source_path = sentence.source_file.file_path if sentence.source_file else None
        if source_path:
            # Subtitle files (SRT/VTT/ASS) are not audio files — we need the
            # corresponding media file next to it or we look in data/audio.
            path = Path(source_path)
            if is_valid_media(path):
                return str(path)
            # Try same stem with common media extensions next to the subtitle
            for ext in (".mp4", ".mkv", ".avi", ".mov", ".webm", ".mp3", ".m4a"):
                candidate = path.with_suffix(ext)
                if candidate.exists() and is_valid_media(candidate):
                    return str(candidate)

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            "No source_audio_path was provided and no valid media file could be "
            "resolved from the sentences' source files.  Please provide an "
            "explicit source_audio_path or upload a media file via "
            "POST /api/audio/sources."
        ),
    )


def _gather_audio_dir_sources(audio_dir: Path) -> list[Path]:
    """Return all media files found recursively under *audio_dir*.

    Only files that pass :func:`is_valid_media` are returned.
    """
    sources: list[Path] = []
    if not audio_dir.exists():
        return sources

    for root, _dirs, files in os.walk(audio_dir):
        for fname in files:
            fpath = Path(root) / fname
            # Quick extension check before invoking ffprobe
            if fpath.suffix.lower() not in {
                ".mp3", ".mp4", ".mkv", ".avi", ".mov", ".webm",
                ".m4a", ".flac", ".wav", ".aac", ".ogg",
            }:
                continue
            if is_valid_media(fpath):
                sources.append(fpath)

    return sorted(sources)


# ---------------------------------------------------------------------------
# 1. POST /extract — Extract audio clips for sentences
# ---------------------------------------------------------------------------


@audio_router.post("/extract", response_model=ExtractResponse)
async def extract_audio(
    body: ExtractRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Extract audio clips for one or more sentences from a source media file.

    If ``source_audio_path`` is not provided, the service attempts to infer
    it from the sentences' parent ``SourceFile`` records or from media files
    alongside the subtitle files.
    """
    if not body.sentence_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="sentence_ids must not be empty",
        )

    # Fetch sentences from the database
    result = await db.execute(
        select(Sentence)
        .where(Sentence.id.in_(body.sentence_ids))
        .order_by(Sentence.index)
    )
    sentences: list[Sentence] = list(result.scalars().all())

    if not sentences:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No sentences found for the provided sentence_ids",
        )

    # Resolve the source audio/video path
    source_path = await _resolve_source_audio_path(
        sentences, body.source_audio_path
    )

    # Build clip specifications: (start_ms, end_ms, sentence_id)
    clips_spec: list[tuple[int, int, str]] = []
    for s in sentences:
        clips_spec.append((s.start_ms, s.end_ms, s.id))

    # Extract
    extractor = _get_extractor()
    output_dir = settings.audio_dir / "clips"

    if settings.audio_worker_mode == "arq":
        # Enqueue to arq worker and return immediately
        try:
            from arq import create_pool
            from arq.connections import RedisSettings

            redis = await create_pool(RedisSettings.from_dsn(settings.redis_url))
            job = await redis.enqueue_job(
                "extract_clips_batch_job",
                str(source_path),
                clips_spec,
                str(output_dir),
            )
            return {
                "job_id": job.job_id,
                "status": "queued",
                "clips": [],
                "message": (
                    f"Audio extraction queued as job {job.job_id}. "
                    "Poll GET /api/audio/jobs/{job_id} for results."
                ),
            }
        except Exception as exc:
            logger.warning("arq enqueue failed, falling back to inline: %s", exc)
            # Fall through to inline execution

    output_paths = extractor.extract_clips_batch(source_path, clips_spec, output_dir)

    # Build response and persist ExtractedAudio records
    clip_infos: list[dict[str, Any]] = []
    for sent, out_path in zip(sentences, output_paths):
        duration_ms = int(get_audio_duration(out_path))

        # Upsert ExtractedAudio record (unique per sentence_id)
        existing = await db.execute(
            select(ExtractedAudio).where(ExtractedAudio.sentence_id == sent.id)
        )
        existing_audio = existing.scalar_one_or_none()
        if existing_audio:
            existing_audio.audio_path = str(out_path)
            existing_audio.source_path = source_path
        else:
            db.add(
                ExtractedAudio(
                    id=str(uuid.uuid4()),
                    sentence_id=sent.id,
                    audio_path=str(out_path),
                    source_path=source_path,
                )
            )

        clip_infos.append(
            {
                "sentence_id": sent.id,
                "audio_path": str(out_path),
                "duration_ms": duration_ms,
            }
        )

    await db.commit()

    logger.info(
        "Extracted %d clips from %s", len(clip_infos), Path(source_path).name
    )

    return {"clips": clip_infos}


# ---------------------------------------------------------------------------
# 2. POST /stitch — Stitch audio clips together
# ---------------------------------------------------------------------------


@audio_router.post("/stitch", response_model=StitchResponse)
async def stitch_audio(
    body: StitchRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Stitch previously extracted audio clips into a single MP3 file.

    If no clips have been extracted for a sentence, a 404 is returned.
    """
    if not body.sentence_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="sentence_ids must not be empty",
        )

    # Look up ExtractedAudio paths in order of sentence_ids
    clip_paths: list[Path] = []
    missing_ids: list[str] = []

    for sid in body.sentence_ids:
        result = await db.execute(
            select(ExtractedAudio).where(ExtractedAudio.sentence_id == sid)
        )
        audio_record = result.scalar_one_or_none()
        if audio_record and Path(audio_record.audio_path).exists():
            clip_paths.append(Path(audio_record.audio_path))
        else:
            missing_ids.append(sid)

    if missing_ids:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Extracted audio not found for sentence_ids: {missing_ids}. "
                "Run POST /api/audio/extract first."
            ),
        )

    if not clip_paths:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid audio clips found to stitch",
        )

    # Determine output filename
    output_name = body.output_name or f"stitch_{uuid.uuid4().hex[:8]}.mp3"
    if not output_name.endswith(".mp3"):
        output_name += ".mp3"

    output_path = settings.audio_dir / "stitched" / output_name

    # Stitch
    extractor = _get_extractor()

    if settings.audio_worker_mode == "arq":
        try:
            from arq import create_pool
            from arq.connections import RedisSettings

            redis = await create_pool(RedisSettings.from_dsn(settings.redis_url))
            job = await redis.enqueue_job(
                "stitch_clips_job",
                [str(p) for p in clip_paths],
                str(output_path),
                0,  # crossfade_ms
            )
            return {
                "job_id": job.job_id,
                "status": "queued",
                "output_path": str(output_path),
                "clip_count": len(clip_paths),
                "message": f"Stitching queued as job {job.job_id}.",
            }
        except Exception as exc:
            logger.warning("arq enqueue failed, falling back to inline: %s", exc)

    stitched_path = extractor.stitch_clips(clip_paths, output_path)

    total_duration_ms = get_audio_duration(stitched_path)

    logger.info(
        "Stitched %d clips → %s (%.0f ms)",
        len(clip_paths),
        output_name,
        total_duration_ms,
    )

    return {
        "output_path": str(stitched_path),
        "total_duration_ms": total_duration_ms,
        "clip_count": len(clip_paths),
    }


# ---------------------------------------------------------------------------
# 3. GET /{sentence_id} — Stream audio for a sentence
# ---------------------------------------------------------------------------


@audio_router.get("/{sentence_id}")
async def get_audio(
    sentence_id: str,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Return the extracted audio file for a sentence as a streaming response.

    If the audio has not been extracted yet, returns a 404 with instructions
    for how to trigger extraction.
    """
    # Verify the sentence exists
    await _get_sentence_or_404(sentence_id, db)

    # Look up the extracted audio record
    result = await db.execute(
        select(ExtractedAudio).where(ExtractedAudio.sentence_id == sentence_id)
    )
    audio_record = result.scalar_one_or_none()

    if audio_record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Audio has not been extracted for sentence '{sentence_id}'. "
                "Call POST /api/audio/extract with this sentence_id first."
            ),
        )

    audio_path = Path(audio_record.audio_path)
    if not audio_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Audio file for sentence '{sentence_id}' is missing from disk "
                f"(expected at {audio_record.audio_path}). "
                "Re-run POST /api/audio/extract to regenerate it."
            ),
        )

    def _file_iterator(file_path: Path, chunk_size: int = 65536):
        """Yield chunks from *file_path* for streaming."""
        with open(file_path, mode="rb") as f:
            while chunk := f.read(chunk_size):
                yield chunk

    return StreamingResponse(
        _file_iterator(audio_path),
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": f"inline; filename={audio_path.name}",
            "Accept-Ranges": "bytes",
        },
    )


# ---------------------------------------------------------------------------
# 4. GET /sources — List available audio/video source files
# ---------------------------------------------------------------------------


@audio_router.get("/sources", response_model=AudioSourcesResponse)
async def list_audio_sources() -> dict[str, Any]:
    """Scan the ``data/audio`` directory and return all valid media files with
    their durations.

    Only files that ffprobe can parse as valid media are included.
    """
    audio_dir = settings.audio_dir
    sources = _gather_audio_dir_sources(audio_dir)

    items: list[dict[str, Any]] = []
    for fpath in sources:
        try:
            duration = get_audio_duration(fpath)
        except (FileNotFoundError, RuntimeError):
            continue
        items.append(
            {
                "path": str(fpath),
                "filename": fpath.name,
                "duration_ms": duration,
            }
        )

    return {"sources": items, "total": len(items)}


# ---------------------------------------------------------------------------
# 5. POST /sources — Register / upload an audio or video source file
# ---------------------------------------------------------------------------


@audio_router.post(
    "/sources",
    response_model=RegisterSourceResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_audio_source(
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Upload an audio or video source file to the ``data/audio`` directory.

    The file is saved with a UUID prefix to avoid collisions and validated
    with ffprobe.  After upload the duration is computed and returned.
    """
    audio_dir = settings.audio_dir
    audio_dir.mkdir(parents=True, exist_ok=True)

    file_id = str(uuid.uuid4())
    safe_filename = f"{file_id}_{file.filename or 'audio_source'}"
    dest_path = audio_dir / safe_filename

    # Write the uploaded file to disk
    try:
        content = await file.read()
        if not content:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty",
            )
        dest_path.write_bytes(content)
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file: {exc}",
        ) from exc

    # Validate it is a playable media file
    if not is_valid_media(dest_path):
        _remove_file_safe(dest_path)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Uploaded file '{file.filename}' is not a valid audio/video "
                "file (ffprobe could not parse it)."
            ),
        )

    duration_ms = get_audio_duration(dest_path)

    logger.info(
        "Registered audio source '%s' (id=%s, %.0f ms)",
        file.filename,
        file_id,
        duration_ms,
    )

    return {
        "source_id": file_id,
        "filename": file.filename or "audio_source",
        "file_path": str(dest_path),
        "duration_ms": duration_ms,
    }


# ---------------------------------------------------------------------------
# 6. POST /translate-and-speak — Translate sentences and generate TTS
# ---------------------------------------------------------------------------


@audio_router.post("/translate-and-speak", response_model=TranslateAndSpeakResponse)
async def translate_and_speak(
    body: TranslateAndSpeakRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Translate English sentences to target languages and generate TTS audio.

    For each sentence:
      1. Translates idiomatically via the Claude API.
      2. Generates neural TTS audio via edge-tts.
      3. Persists ``Translation`` records in the database.

    The TTS audio files are stored in ``data/audio/tts/``.
    """
    if not body.sentence_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="sentence_ids must not be empty",
        )

    if not body.target_languages:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="target_languages must not be empty",
        )

    # Validate target languages
    valid_langs = set({
        "fr", "es", "de", "ja", "zh", "it", "pt", "ko",
        "he", "ar", "ru", "pl", "nl", "tr", "sv", "da",
        "fi", "nb", "th", "vi", "id", "ms", "hi",
    })
    invalid = set(body.target_languages) - valid_langs
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported target languages: {sorted(invalid)}. "
                   f"Supported: {sorted(valid_langs)}",
        )

    # Fetch sentences
    result = await db.execute(
        select(Sentence)
        .where(Sentence.id.in_(body.sentence_ids))
        .order_by(Sentence.index)
    )
    sentences: list[Sentence] = list(result.scalars().all())

    if not sentences:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No sentences found for the provided sentence_ids",
        )

    # Pre-fetch extracted audio for all requested sentences in one query
    audio_stmt = select(ExtractedAudio).where(
        ExtractedAudio.sentence_id.in_(body.sentence_ids)
    )
    audio_result = await db.execute(audio_stmt)
    audio_by_sentence: dict[str, str] = {
        a.sentence_id: a.audio_path for a in audio_result.scalars().all()
    }

    translator = TranslatorService()
    tts_output_dir = settings.audio_dir / "tts"
    tts_output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []

    for sentence in sentences:
        # Generate the learning card (translation + TTS in one call)
        try:
            original_audio = audio_by_sentence.get(sentence.id)
            card = await translator.generate_learning_card(
                sentence=sentence.text,
                target_langs=body.target_languages,
                output_dir=tts_output_dir / sentence.id,
                original_audio_path=original_audio,
            )
        except Exception as exc:
            logger.error(
                "Failed to translate/generate TTS for sentence %s: %s",
                sentence.id,
                exc,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    f"Translation/TTS failed for sentence '{sentence.id}': {exc}"
                ),
            ) from exc

        # Persist Translation records
        translations_map: dict[str, TranslationResult] = {}
        for lang, lang_data in card["translations"].items():
            translation = Translation(
                id=str(uuid.uuid4()),
                sentence_id=sentence.id,
                language=lang,
                translated_text=lang_data["text"],
                translator_model=settings.llm_model,
                tts_audio_path=lang_data["audio"],
            )
            db.add(translation)

            translations_map[lang] = TranslationResult(
                text=lang_data["text"],
                audio_path=lang_data["audio"],
            )

        results.append(
            {
                "sentence_id": sentence.id,
                "original_text": card["original"]["text"],
                "original_audio_path": card["original"]["audio"],
                "translations": translations_map,
            }
        )

    await db.commit()

    logger.info(
        "Translated %d sentences to %d languages; %d TTS files generated",
        len(sentences),
        len(body.target_languages),
        len(sentences) * len(body.target_languages),
    )

    return {"results": results}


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
