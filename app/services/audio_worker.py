"""Arq worker for audio processing tasks (extraction, stitching, normalisation).

Keeps CPU-intensive ffmpeg operations off the FastAPI event loop.

Usage (via arq CLI):
    arq app.services.audio_worker.WorkerSettings
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.config import settings
from app.services.audio_extractor import AudioExtractor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reusable extractor (created once per worker process)
# ---------------------------------------------------------------------------

_extractor: AudioExtractor | None = None


def _get_extractor() -> AudioExtractor:
    global _extractor
    if _extractor is None:
        _extractor = AudioExtractor(
            ffmpeg_path=settings.ffmpeg_path,
            padding_ms=settings.audio_padding_ms,
            silence_gap_ms=settings.silence_gap_ms,
        )
    return _extractor


# ---------------------------------------------------------------------------
# Arq job functions
# ---------------------------------------------------------------------------


async def extract_clip_job(
    ctx: dict,
    source_path: str,
    start_ms: int,
    end_ms: int,
    output_path: str,
) -> dict[str, Any]:
    """Extract a single audio clip from a media file.

    Returns:
        ``{"output_path": str, "duration_ms": int}`` or ``{"error": str}``.
    """
    extractor = _get_extractor()
    try:
        result = extractor.extract_clip(
            source_path=Path(source_path),
            start_ms=start_ms,
            end_ms=end_ms,
            output_path=Path(output_path),
        )
        logger.info("Extracted clip: %s", result.name)
        return {"output_path": str(result)}
    except Exception as exc:
        logger.exception("Failed to extract clip from %s", source_path)
        return {"error": str(exc)}


async def extract_clips_batch_job(
    ctx: dict,
    source_path: str,
    clips: list[tuple[int, int, str]],  # [(start_ms, end_ms, sentence_id), ...]
    output_dir: str,
) -> dict[str, Any]:
    """Extract multiple clips from a single source file.

    Returns:
        ``{"output_paths": list[str], "count": int}`` or ``{"error": str}``.
    """
    extractor = _get_extractor()
    try:
        results = extractor.extract_clips_batch(
            source_path=Path(source_path),
            clips=clips,
            output_dir=Path(output_dir),
        )
        logger.info("Batch-extracted %d clips from %s", len(results), source_path)
        return {"output_paths": [str(p) for p in results], "count": len(results)}
    except Exception as exc:
        logger.exception("Failed to batch-extract from %s", source_path)
        return {"error": str(exc)}


async def stitch_clips_job(
    ctx: dict,
    clip_paths: list[str],
    output_path: str,
    crossfade_ms: int = 0,
) -> dict[str, Any]:
    """Stitch audio clips together with silence gaps.

    Returns:
        ``{"output_path": str}`` or ``{"error": str}``.
    """
    extractor = _get_extractor()
    try:
        result = extractor.stitch_clips(
            clip_paths=[Path(p) for p in clip_paths],
            output_path=Path(output_path),
            crossfade_ms=crossfade_ms,
        )
        logger.info("Stitched %d clips → %s", len(clip_paths), result.name)
        return {"output_path": str(result)}
    except Exception as exc:
        logger.exception("Failed to stitch %d clips", len(clip_paths))
        return {"error": str(exc)}


async def normalize_loudness_job(
    ctx: dict,
    audio_path: str,
) -> dict[str, Any]:
    """Normalise an audio file to -23 LUFS (EBU R128).

    Returns:
        ``{"output_path": str}`` or ``{"error": str}``.
    """
    extractor = _get_extractor()
    try:
        result = extractor.normalize_loudness(Path(audio_path))
        logger.info("Normalised: %s", result.name)
        return {"output_path": str(result)}
    except Exception as exc:
        logger.exception("Failed to normalise %s", audio_path)
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Worker settings for arq CLI
# ---------------------------------------------------------------------------

try:
    from arq.connections import RedisSettings

    _HAS_ARQ = True
except ImportError:  # pragma: no cover
    RedisSettings = None  # type: ignore[assignment]
    _HAS_ARQ = False


class WorkerSettings:
    """Settings for ``arq app.services.audio_worker.WorkerSettings``."""

    if _HAS_ARQ:
        redis_settings = RedisSettings.from_dsn(settings.redis_url)
    functions = [
        extract_clip_job,
        extract_clips_batch_job,
        stitch_clips_job,
        normalize_loudness_job,
    ]
    max_jobs = 4  # Parallel audio jobs (CPU-bound)
    job_timeout = 600  # 10 minutes per job
