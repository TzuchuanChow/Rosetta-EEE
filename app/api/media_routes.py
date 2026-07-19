"""FastAPI router for media operations — screenshots, audio, TTS."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from pathlib import Path

from app.config import settings
from app.db.database import get_db
from app.models.sentence import Sentence, ExtractedAudio
from app.models.screenshot import Screenshot

media_router = APIRouter(prefix="/api/media")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class ExtractScreenshotsRequest(BaseModel):
    sentence_ids: list[str]
    video_path: str
    mode: str = "midpoint"  # "midpoint" | "start" | "end" | "all"


class TranslateRequest(BaseModel):
    sentence_ids: list[str]
    target_languages: list[str]


class ExtractAudioRequest(BaseModel):
    sentence_ids: list[str]
    source_audio_path: str | None = None


class StitchAudioRequest(BaseModel):
    sentence_ids: list[str]
    output_name: str | None = None


# ---------------------------------------------------------------------------
# Screenshot endpoints
# ---------------------------------------------------------------------------


@media_router.post("/screenshots")
async def extract_screenshots(req: ExtractScreenshotsRequest, db: AsyncSession = Depends(get_db)):
    """Extract video frames for the given sentences."""
    from app.services.screenshot_extractor import ScreenshotExtractor

    # Validate video exists
    video_path = Path(req.video_path)
    if not video_path.exists():
        raise HTTPException(status_code=404, detail=f"Video not found: {req.video_path}")

    # Load sentences
    stmt = select(Sentence).where(Sentence.id.in_(req.sentence_ids))
    result = await db.execute(stmt)
    sentences_db = result.scalars().all()

    if not sentences_db:
        raise HTTPException(status_code=404, detail="No sentences found")

    sentences_data = [
        {"id": s.id, "start_ms": s.start_ms, "end_ms": s.end_ms}
        for s in sentences_db
    ]

    extractor = ScreenshotExtractor(
        ffmpeg_path=settings.ffmpeg_path,
        output_dir=settings.screenshot_dir,
    )

    try:
        results = extractor.extract_frames_for_sentences(
            video_path=video_path,
            sentences=sentences_data,
            mode=req.mode,
            quality=settings.screenshot_quality,
        )

        screenshots = []
        for r in results:
            for path in r["screenshot_paths"]:
                screenshot = Screenshot(
                    sentence_id=r["sentence_id"],
                    file_path=str(path),
                    timestamp_ms=0,  # will be set per path
                    frame_type=req.mode,
                    source_video_path=str(video_path),
                    quality=settings.screenshot_quality,
                )
                db.add(screenshot)
                screenshots.append(screenshot)

        await db.commit()

        return {
            "screenshots": [
                {
                    "id": s.id,
                    "sentence_id": s.sentence_id,
                    "file_path": s.file_path,
                    "frame_type": s.frame_type,
                    "source_video_path": s.source_video_path,
                }
                for s in screenshots
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@media_router.get("/screenshots/{screenshot_id}")
async def get_screenshot(screenshot_id: str, db: AsyncSession = Depends(get_db)):
    """Serve a screenshot image file."""
    stmt = select(Screenshot).where(Screenshot.id == screenshot_id)
    result = await db.execute(stmt)
    screenshot = result.scalar_one_or_none()

    if not screenshot:
        raise HTTPException(status_code=404, detail="Screenshot not found")

    file_path = Path(screenshot.file_path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Screenshot file not found on disk")

    return FileResponse(
        path=str(file_path),
        media_type="image/jpeg",
        filename=file_path.name,
    )


@media_router.get("/screenshots")
async def list_screenshots(sentence_id: str | None = None, db: AsyncSession = Depends(get_db)):
    """List screenshots, optionally filtered by sentence."""
    stmt = select(Screenshot)
    if sentence_id:
        stmt = stmt.where(Screenshot.sentence_id == sentence_id)

    result = await db.execute(stmt)
    screenshots = result.scalars().all()

    return {
        "screenshots": [
            {
                "id": s.id,
                "sentence_id": s.sentence_id,
                "file_path": s.file_path,
                "timestamp_ms": s.timestamp_ms,
                "frame_type": s.frame_type,
                "source_video_path": s.source_video_path,
                "width": s.width,
                "height": s.height,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
            for s in screenshots
        ]
    }


# ---------------------------------------------------------------------------
# Audio extraction (uses existing audio_extractor service)
# ---------------------------------------------------------------------------


@media_router.post("/audio/extract")
async def extract_audio(req: ExtractAudioRequest, db: AsyncSession = Depends(get_db)):
    """Extract audio clips for sentences."""
    from app.services.audio_extractor import AudioExtractor

    stmt = select(Sentence).where(Sentence.id.in_(req.sentence_ids))
    result = await db.execute(stmt)
    sentences_db = result.scalars().all()

    if not sentences_db:
        raise HTTPException(status_code=404, detail="No sentences found")

    source_path = req.source_audio_path
    if not source_path:
        # Try to find from sentence's source file
        first = sentences_db[0]
        source_path = first.source_file.file_path if first.source_file else None

    if not source_path:
        raise HTTPException(status_code=400, detail="No source audio path provided or found")

    extractor = AudioExtractor(
        ffmpeg_path=settings.ffmpeg_path,
        padding_ms=settings.audio_padding_ms,
    )

    clips = []
    for s in sentences_db:
        output_path = settings.audio_dir / f"{s.id}.mp3"
        try:
            result_path = extractor.extract_clip(
                source_path=str(source_path),
                start_ms=s.start_ms,
                end_ms=s.end_ms,
                output_path=output_path,
            )

            audio = ExtractedAudio(
                sentence_id=s.id,
                audio_path=str(result_path),
                source_path=str(source_path),
            )
            db.add(audio)
            clips.append({"sentence_id": s.id, "audio_path": str(result_path)})
        except Exception as e:
            clips.append({"sentence_id": s.id, "audio_path": None, "error": str(e)})

    await db.commit()

    return {"clips": clips}


@media_router.post("/audio/stitch")
async def stitch_audio(req: StitchAudioRequest, db: AsyncSession = Depends(get_db)):
    """Stitch extracted audio clips into a single MP3."""
    from app.services.audio_extractor import AudioExtractor

    stmt = select(ExtractedAudio).where(ExtractedAudio.sentence_id.in_(req.sentence_ids))
    result = await db.execute(stmt)
    audio_records = result.scalars().all()

    if not audio_records:
        raise HTTPException(status_code=404, detail="No extracted audio found for these sentences")

    clip_paths = [Path(a.audio_path) for a in audio_records if Path(a.audio_path).exists()]

    output_name = req.output_name or "compilation"
    output_path = settings.audio_dir / f"{output_name}.mp3"

    extractor = AudioExtractor(silence_gap_ms=settings.silence_gap_ms)
    result_path = extractor.stitch_clips(clip_paths, output_path)

    return {
        "output_path": str(result_path),
        "clip_count": len(clip_paths),
    }


@media_router.post("/translate-and-speak")
async def translate_and_speak(req: TranslateRequest, db: AsyncSession = Depends(get_db)):
    """Translate sentences and generate TTS audio.

    For each sentence, checks the ``ExtractedAudio`` table first to see if
    original audio has already been extracted.  If found, its path is passed
    to ``generate_learning_card`` so the resulting learning card includes
    a reference to the original audio clip alongside the TTS translations.
    """
    from app.services.translator import TranslatorService

    stmt = select(Sentence).where(Sentence.id.in_(req.sentence_ids))
    result = await db.execute(stmt)
    sentences_db = result.scalars().all()

    if not sentences_db:
        raise HTTPException(status_code=404, detail="No sentences found")

    # Pre-fetch extracted audio for all requested sentences in one query
    audio_stmt = select(ExtractedAudio).where(
        ExtractedAudio.sentence_id.in_(req.sentence_ids)
    )
    audio_result = await db.execute(audio_stmt)
    audio_by_sentence: dict[str, str] = {
        a.sentence_id: a.audio_path for a in audio_result.scalars().all()
    }

    translator = TranslatorService()

    results = []
    for s in sentences_db:
        try:
            original_audio = audio_by_sentence.get(s.id)
            card = await translator.generate_learning_card(
                sentence=s.text,
                target_langs=req.target_languages,
                output_dir=settings.audio_dir,
                original_audio_path=original_audio,
            )
            results.append({
                "sentence_id": s.id,
                "original_text": card["original"]["text"],
                "original_audio_path": card["original"]["audio"],
                "translations": {
                    lang: {"text": t["text"], "audio_path": t["audio"]}
                    for lang, t in card["translations"].items()
                },
            })
        except Exception as e:
            results.append({
                "sentence_id": s.id,
                "original_text": s.text,
                "error": str(e),
            })

    return {"results": results}


# ---------------------------------------------------------------------------
# Context / Scene Summary
# ---------------------------------------------------------------------------

from pydantic import BaseModel as _PydanticModel


class SummarizeRequest(_PydanticModel):
    sentence_ids: list[str]
    n_before: int = 3
    n_after: int = 3


@media_router.post("/summarize")
async def summarize_context(req: SummarizeRequest, db: AsyncSession = Depends(get_db)):
    """Generate scene/situation summaries for the given sentences.

    For each sentence, fetches *n_before* and *n_after* neighbouring lines
    from the same source file, then asks the LLM to write a one-sentence
    summary of the scene.  Results are persisted in the ``ContextSummary``
    table and returned.
    """
    from app.models.sentence import ContextSummary
    from app.services.context_summarizer import ContextSummarizer

    summarizer = ContextSummarizer()

    results = await summarizer.batch_summarize(
        db=db,
        sentence_ids=req.sentence_ids,
        n_before=req.n_before,
        n_after=req.n_after,
    )

    # Persist to database
    saved = []
    for r in results:
        if r.get("error") or r.get("summary") is None:
            continue

        # Upsert: check for existing summary for this sentence
        existing_stmt = select(ContextSummary).where(
            ContextSummary.sentence_id == r["sentence_id"]
        )
        existing_result = await db.execute(existing_stmt)
        existing: ContextSummary | None = existing_result.scalar_one_or_none()

        if existing:
            existing.summary = r["summary"]
            existing.context_before = json.dumps(r["context_before"])
            existing.context_after = json.dumps(r["context_after"])
        else:
            cs = ContextSummary(
                sentence_id=r["sentence_id"],
                summary=r["summary"],
                context_before=json.dumps(r["context_before"]),
                context_after=json.dumps(r["context_after"]),
            )
            db.add(cs)

        saved.append({
            "sentence_id": r["sentence_id"],
            "text": r["text"],
            "summary": r["summary"],
            "context_before": r["context_before"],
            "context_after": r["context_after"],
        })

    await db.commit()

    return {"summaries": saved, "total": len(saved)}


@media_router.get("/summarize/{sentence_id}")
async def get_context_summary(sentence_id: str, db: AsyncSession = Depends(get_db)):
    """Get the cached context summary for a single sentence."""
    from app.models.sentence import ContextSummary

    stmt = select(ContextSummary).where(ContextSummary.sentence_id == sentence_id)
    result = await db.execute(stmt)
    cs: ContextSummary | None = result.scalar_one_or_none()

    if cs is None:
        raise HTTPException(status_code=404, detail="No context summary found for this sentence")

    return {
        "sentence_id": cs.sentence_id,
        "summary": cs.summary,
        "context_before": json.loads(cs.context_before) if cs.context_before else [],
        "context_after": json.loads(cs.context_after) if cs.context_after else [],
        "created_at": cs.created_at.isoformat() if cs.created_at else None,
    }
