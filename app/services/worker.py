"""ARQ background job worker configuration.

Provides async job functions for long-running operations:
- Audio clip extraction from source media
- Batch translation and TTS generation
- SetFit model training
- Batch sentence scoring

All job functions manage their own DB sessions and are designed
to run in the ARQ worker process (separate from the FastAPI server).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from arq import create_pool
from arq.connections import RedisSettings
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.database import async_session_maker
from app.models.sentence import ExtractedAudio, Sentence, SourceFile, Translation

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _get_db() -> AsyncSession:
    """Return a new async session. Caller is responsible for closing it."""
    return async_session_maker()


# ---------------------------------------------------------------------------
# Job functions
# ---------------------------------------------------------------------------


async def extract_audio_job(
    ctx: dict[str, Any],
    sentence_ids: list[str],
    source_path: str,
) -> dict[str, Any]:
    """Background job: extract audio clips for the given sentences.

    Iterates over *sentence_ids*, extracts the corresponding audio clip
    from *source_path*, and persists an ``ExtractedAudio`` record for
    each sentence.

    Parameters
    ----------
    ctx : dict
        ARQ job context (contains ``redis``, ``job_id``, etc.).
    sentence_ids : list[str]
        Sentence primary-key UUIDs to extract audio for.
    source_path : str
        Path to the source media file.

    Returns
    -------
    dict
        ``{"status": "ok", "extracted": <count>, "errors": [...], "job_id": str}``
    """
    from app.services.audio_extractor import AudioExtractor

    job_id: str = ctx.get("job_id", "unknown")
    logger.info(
        "extract_audio_job [%s] starting: %d sentences from %s",
        job_id,
        len(sentence_ids),
        source_path,
    )

    extractor = AudioExtractor(
        ffmpeg_path=settings.ffmpeg_path,
        padding_ms=settings.audio_padding_ms,
        silence_gap_ms=settings.silence_gap_ms,
    )

    extracted: list[str] = []
    errors: list[dict[str, Any]] = []

    db = await _get_db()
    try:
        for sid in sentence_ids:
            try:
                # Fetch the sentence to get its timing info.
                stmt = select(Sentence).where(Sentence.id == sid)
                result = await db.execute(stmt)
                sentence = result.scalar_one_or_none()

                if sentence is None:
                    errors.append(
                        {"sentence_id": sid, "error": "Sentence not found in DB"}
                    )
                    continue

                # Determine output path.
                output_path = (
                    Path(settings.audio_dir) / f"{sentence.id}.mp3"
                )

                # Extract the clip.
                output_path = extractor.extract_clip(
                    source_path=source_path,
                    start_ms=sentence.start_ms,
                    end_ms=sentence.end_ms,
                    output_path=output_path,
                )

                # Persist the ExtractedAudio record (upsert-style).
                ea_stmt = select(ExtractedAudio).where(
                    ExtractedAudio.sentence_id == sid
                )
                ea_result = await db.execute(ea_stmt)
                ea = ea_result.scalar_one_or_none()

                if ea is None:
                    ea = ExtractedAudio(
                        sentence_id=sid,
                        audio_path=str(output_path),
                        source_path=source_path,
                    )
                    db.add(ea)
                else:
                    ea.audio_path = str(output_path)
                    ea.source_path = source_path

                await db.commit()
                extracted.append(sid)

            except Exception as exc:
                await db.rollback()
                logger.error(
                    "extract_audio_job [%s] failed for sentence %s: %s",
                    job_id,
                    sid,
                    exc,
                )
                errors.append({"sentence_id": sid, "error": str(exc)})
    finally:
        await db.close()

    logger.info(
        "extract_audio_job [%s] done: %d extracted, %d errors",
        job_id,
        len(extracted),
        len(errors),
    )

    return {
        "status": "ok",
        "extracted": len(extracted),
        "sentence_ids": extracted,
        "errors": errors,
        "job_id": job_id,
    }


async def translate_batch_job(
    ctx: dict[str, Any],
    sentence_ids: list[str],
    target_languages: list[str],
) -> dict[str, Any]:
    """Background job: translate sentences and generate TTS audio.

    For each sentence in *sentence_ids*, translates to every language
    in *target_languages* and generates neural TTS audio.  Translation
    and TTS records are persisted to the database.

    Parameters
    ----------
    ctx : dict
        ARQ job context.
    sentence_ids : list[str]
        Sentence primary-key UUIDs to translate.
    target_languages : list[str]
        Language codes, e.g. ``["fr", "es", "de"]``.

    Returns
    -------
    dict
        ``{"status": "ok", "translated": <count>, "errors": [...], "job_id": str}``
    """
    from app.services.translator import TranslatorService

    job_id: str = ctx.get("job_id", "unknown")
    logger.info(
        "translate_batch_job [%s] starting: %d sentences → %s",
        job_id,
        len(sentence_ids),
        target_languages,
    )

    translator = TranslatorService(api_key=None)
    translated: list[str] = []
    errors: list[dict[str, Any]] = []

    db = await _get_db()
    try:
        for sid in sentence_ids:
            try:
                # Fetch the sentence.
                stmt = select(Sentence).where(Sentence.id == sid)
                result = await db.execute(stmt)
                sentence = result.scalar_one_or_none()

                if sentence is None:
                    errors.append(
                        {"sentence_id": sid, "error": "Sentence not found in DB"}
                    )
                    continue

                # Generate the learning card (translations + TTS).
                tts_output_dir = Path(settings.audio_dir) / sid
                card = await translator.generate_learning_card(
                    sentence=sentence.text,
                    target_langs=target_languages,
                    output_dir=tts_output_dir,
                )

                # Persist each translation.
                for lang_code, tl_data in card.get("translations", {}).items():
                    # Check for existing translation.
                    tl_stmt = select(Translation).where(
                        Translation.sentence_id == sid,
                        Translation.language == lang_code,
                    )
                    tl_result = await db.execute(tl_stmt)
                    existing = tl_result.scalar_one_or_none()

                    if existing is None:
                        new_tl = Translation(
                            sentence_id=sid,
                            language=lang_code,
                            translated_text=tl_data["text"],
                            translator_model="claude-sonnet-4-6",
                            tts_audio_path=tl_data.get("audio"),
                        )
                        db.add(new_tl)
                    else:
                        existing.translated_text = tl_data["text"]
                        existing.translator_model = "claude-sonnet-4-6"
                        existing.tts_audio_path = tl_data.get("audio")

                await db.commit()
                translated.append(sid)

            except Exception as exc:
                await db.rollback()
                logger.error(
                    "translate_batch_job [%s] failed for sentence %s: %s",
                    job_id,
                    sid,
                    exc,
                )
                errors.append({"sentence_id": sid, "error": str(exc)})
    finally:
        await db.close()

    logger.info(
        "translate_batch_job [%s] done: %d translated, %d errors",
        job_id,
        len(translated),
        len(errors),
    )

    return {
        "status": "ok",
        "translated": len(translated),
        "sentence_ids": translated,
        "errors": errors,
        "job_id": job_id,
    }


async def train_setfit_job(
    ctx: dict[str, Any],
    annotations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Background job: train the SetFit classifier on the provided annotations.

    Each annotation dict must contain: ``sentence_id``, ``text``, ``label``
    (bool), and ``annotated_at``.

    Parameters
    ----------
    ctx : dict
        ARQ job context.
    annotations : list[dict]
        Annotation records to train on.

    Returns
    -------
    dict
        ``{"status": "ok", "version": <int>, "trained_on": <int>, "job_id": str}``
    """
    from app.backends.setfit_classifier import SetFitClassifierBackend

    job_id: str = ctx.get("job_id", "unknown")
    logger.info(
        "train_setfit_job [%s] starting: %d annotations",
        job_id,
        len(annotations),
    )

    try:
        backend = SetFitClassifierBackend(
            api_key=None,
            model_dir=settings.model_dir,
        )
        await backend.initialize(annotations)

        logger.info(
            "train_setfit_job [%s] done: model trained, version %d",
            job_id,
            backend._version,
        )

        return {
            "status": "ok",
            "version": backend._version,
            "trained_on": len(annotations),
            "job_id": job_id,
        }
    except Exception as exc:
        logger.error(
            "train_setfit_job [%s] failed: %s",
            job_id,
            exc,
        )
        return {
            "status": "error",
            "error": str(exc),
            "job_id": job_id,
        }


async def batch_score_job(
    ctx: dict[str, Any],
    source_id: str,
    backend_name: str,
) -> dict[str, Any]:
    """Background job: score all sentences from a source file using the
    specified backend.

    Parameters
    ----------
    ctx : dict
        ARQ job context.
    source_id : str
        UUID of the ``SourceFile`` to score sentences from.
    backend_name : str
        Name of the scoring backend to use
        (``"fewshot_llm"``, ``"embedding_rerank"``, or ``"setfit_classifier"``).

    Returns
    -------
    dict
        ``{"status": "ok", "scored": <count>, "source_id": str, "backend": str, "job_id": str}``
    """
    from app.backends.embedding_rerank import EmbeddingRerankBackend
    from app.backends.fewshot_llm import FewShotLLMBackend
    from app.backends.setfit_classifier import SetFitClassifierBackend
    from app.models.annotation import Annotation

    job_id: str = ctx.get("job_id", "unknown")
    logger.info(
        "batch_score_job [%s] starting: source=%s, backend=%s",
        job_id,
        source_id,
        backend_name,
    )

    db = await _get_db()
    try:
        # 1. Fetch the source file to verify it exists.
        sf_stmt = select(SourceFile).where(SourceFile.id == source_id)
        sf_result = await db.execute(sf_stmt)
        source_file = sf_result.scalar_one_or_none()

        if source_file is None:
            return {
                "status": "error",
                "error": f"SourceFile {source_id} not found",
                "job_id": job_id,
            }

        # 2. Fetch all sentences for this source.
        sent_stmt = select(Sentence).where(Sentence.source_file_id == source_id)
        sent_result = await db.execute(sent_stmt)
        sentences = sent_result.scalars().all()

        if not sentences:
            logger.info(
                "batch_score_job [%s]: no sentences found for source %s",
                job_id,
                source_id,
            )
            return {
                "status": "ok",
                "scored": 0,
                "source_id": source_id,
                "backend": backend_name,
                "job_id": job_id,
            }

        # 3. Fetch existing annotations for initialisation.
        ann_stmt = select(Annotation).join(
            Sentence, Annotation.sentence_id == Sentence.id
        ).where(Sentence.source_file_id == source_id)
        ann_result = await db.execute(ann_stmt)
        annotations_rows = ann_result.scalars().all()

        annotation_dicts: list[dict[str, Any]] = []
        for ann in annotations_rows:
            # Fetch the sentence text for each annotation.
            s_stmt = select(Sentence).where(Sentence.id == ann.sentence_id)
            s_res = await db.execute(s_stmt)
            s_row = s_res.scalar_one_or_none()
            annotation_dicts.append({
                "sentence_id": ann.sentence_id,
                "text": s_row.text if s_row else "",
                "label": ann.label,
                "annotated_at": ann.annotated_at.isoformat() if ann.annotated_at else "",
            })

        # 4. Initialise the backend.
        if backend_name == "fewshot_llm":
            backend = FewShotLLMBackend(api_key=None)
        elif backend_name == "embedding_rerank":
            backend = EmbeddingRerankBackend(api_key=None)
        elif backend_name == "setfit_classifier":
            backend = SetFitClassifierBackend(
                api_key=None,
                model_dir=settings.model_dir,
            )
        else:
            return {
                "status": "error",
                "error": f"Unknown backend: {backend_name}",
                "job_id": job_id,
            }

        if annotation_dicts:
            await backend.initialize(annotation_dicts)

        # 5. Score all sentences.
        sent_dicts = [
            {"id": s.id, "text": s.text} for s in sentences
        ]

        scored = await backend.score(sent_dicts)
        await backend.get_explanations(scored)

        # 6. Persist scores as BackendComparison records (optional but useful).
        #    Also update existing Annotation records with backend scores if they exist.
        from app.models.annotation import BackendComparison

        scored_by_id: dict[str, Any] = {s.sentence_id: s for s in scored}

        for sent in sentences:
            sc = scored_by_id.get(sent.id)
            if sc is None:
                continue

            # Upsert BackendComparison for this sentence+batch.
            bc_stmt = select(BackendComparison).where(
                BackendComparison.sentence_id == sent.id,
                BackendComparison.batch_id == job_id,
            )
            bc_result = await db.execute(bc_stmt)
            bc = bc_result.scalar_one_or_none()

            if bc is None:
                bc = BackendComparison(
                    sentence_id=sent.id,
                    batch_id=job_id,
                    backend_name=backend_name,
                )
                db.add(bc)

            bc.score = sc.score
            bc.explanation = sc.explanation

            # Update existing annotation with backend score if present.
            ann_stmt2 = select(Annotation).where(
                Annotation.sentence_id == sent.id,
                Annotation.batch_id == job_id,
            )
            ann_res2 = await db.execute(ann_stmt2)
            ann_row = ann_res2.scalar_one_or_none()
            if ann_row is not None:
                ann_row.backend_used = backend_name
                ann_row.backend_score = sc.score

        await db.commit()

        logger.info(
            "batch_score_job [%s] done: %d sentences scored with %s",
            job_id,
            len(scored),
            backend_name,
        )

        return {
            "status": "ok",
            "scored": len(scored),
            "source_id": source_id,
            "backend": backend_name,
            "job_id": job_id,
        }

    except Exception as exc:
        await db.rollback()
        logger.error(
            "batch_score_job [%s] failed: %s",
            job_id,
            exc,
        )
        return {
            "status": "error",
            "error": str(exc),
            "source_id": source_id,
            "backend": backend_name,
            "job_id": job_id,
        }
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# ARQ Worker configuration
# ---------------------------------------------------------------------------


class WorkerSettings:
    """Configuration class consumed by the ``arq`` CLI worker.

    Usage::

        arq app.services.worker.WorkerSettings

    """

    redis_settings = RedisSettings.from_dsn(settings.redis_url)

    functions: list[Any] = [
        extract_audio_job,
        translate_batch_job,
        train_setfit_job,
        batch_score_job,
    ]

    max_jobs: int = 10
    job_timeout: int = 600  # 10 minutes for long-running jobs
    keep_result: int = 3600  # Keep results for 1 hour


# ---------------------------------------------------------------------------
# Convenience helpers to enqueue jobs from the web process
# ---------------------------------------------------------------------------


async def enqueue_extract_audio(
    sentence_ids: list[str],
    source_path: str,
) -> Any:
    """Enqueue an audio extraction job.

    Call this from your FastAPI route handlers to offload extraction
    to the ARQ worker process.
    """
    redis = await create_pool(WorkerSettings.redis_settings)
    job = await redis.enqueue_job(
        "extract_audio_job",
        sentence_ids,
        source_path,
    )
    return job


async def enqueue_translate_batch(
    sentence_ids: list[str],
    target_languages: list[str],
) -> Any:
    """Enqueue a batch translation + TTS job."""
    redis = await create_pool(WorkerSettings.redis_settings)
    job = await redis.enqueue_job(
        "translate_batch_job",
        sentence_ids,
        target_languages,
    )
    return job


async def enqueue_train_setfit(
    annotations: list[dict[str, Any]],
) -> Any:
    """Enqueue a SetFit training job."""
    redis = await create_pool(WorkerSettings.redis_settings)
    job = await redis.enqueue_job(
        "train_setfit_job",
        annotations,
    )
    return job


async def enqueue_batch_score(
    source_id: str,
    backend_name: str,
) -> Any:
    """Enqueue a batch scoring job."""
    redis = await create_pool(WorkerSettings.redis_settings)
    job = await redis.enqueue_job(
        "batch_score_job",
        source_id,
        backend_name,
    )
    return job
