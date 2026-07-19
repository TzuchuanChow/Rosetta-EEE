"""FastAPI router for vocabulary extraction and dictionary operations."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db
from app.models.sentence import Sentence
from app.models.vocabulary import VocabularyItem
from app.services.vocab_extractor import VocabExtractor

router = APIRouter()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class ExtractVocabRequest(BaseModel):
    sentence_id: str = Field(..., description="Sentence to extract vocab from")
    definition_lang: str = Field("zh", description="Definition language code")
    min_cefr: str = Field("A1", description="Minimum CEFR level to include")


class VocabWord(BaseModel):
    id: str
    word: str
    lemma: str | None
    pos: str | None
    definition: str | None
    cefr_level: str | None
    is_phrase: bool


class ExtractVocabResponse(BaseModel):
    sentence_id: str
    words: list[VocabWord]
    count: int


class BatchExtractRequest(BaseModel):
    sentence_ids: list[str] = Field(
        ..., min_length=1, max_length=30,
        description="Sentence IDs to extract vocab from",
    )
    definition_lang: str = Field("zh")


class BatchExtractResponse(BaseModel):
    results: dict[str, list[VocabWord]]
    total_words: int
    sentences_processed: int


class VocabListResponse(BaseModel):
    items: list[dict]
    total: int
    limit: int
    offset: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_extractor: VocabExtractor | None = None


def _get_extractor() -> VocabExtractor:
    global _extractor
    if _extractor is None:
        _extractor = VocabExtractor()
    return _extractor


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/extract", response_model=ExtractVocabResponse)
async def extract_vocab(
    body: ExtractVocabRequest,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Extract vocabulary from a single sentence and persist results.

    Previously extracted words for this sentence are deleted and replaced.
    """
    # Verify sentence exists
    stmt = select(Sentence).where(Sentence.id == body.sentence_id)
    result = await session.execute(stmt)
    sentence: Sentence | None = result.scalar()
    if sentence is None:
        raise HTTPException(status_code=404, detail="Sentence not found")

    # Delete old vocab for this sentence
    from sqlalchemy import delete as sa_delete
    await session.execute(
        sa_delete(VocabularyItem).where(
            VocabularyItem.sentence_id == body.sentence_id
        )
    )

    # Extract
    extractor = _get_extractor()
    words = await extractor.extract(
        sentence_text=sentence.text,
        definition_lang=body.definition_lang,
        min_cefr=body.min_cefr,
    )

    # Persist
    saved: list[dict] = []
    for w in words:
        item = VocabularyItem(
            id=str(uuid.uuid4()),
            sentence_id=body.sentence_id,
            word=w["word"],
            lemma=w["lemma"],
            pos=w["pos"],
            definition=w["definition"],
            definition_lang=body.definition_lang,
            cefr_level=w["cefr_level"],
            is_phrase=w["is_phrase"],
            source="llm",
        )
        session.add(item)
        saved.append({
            "id": item.id,
            "word": item.word,
            "lemma": item.lemma,
            "pos": item.pos,
            "definition": item.definition,
            "cefr_level": item.cefr_level,
            "is_phrase": item.is_phrase,
        })

    await session.commit()

    return {
        "sentence_id": body.sentence_id,
        "words": saved,
        "count": len(saved),
    }


@router.post("/batch-extract", response_model=BatchExtractResponse)
async def batch_extract_vocab(
    body: BatchExtractRequest,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Extract vocabulary from multiple sentences in a single LLM call."""
    # Fetch sentences
    stmt = select(Sentence).where(Sentence.id.in_(body.sentence_ids))
    result = await session.execute(stmt)
    sentences: list[Sentence] = list(result.scalars().all())

    if not sentences:
        raise HTTPException(status_code=404, detail="No sentences found")

    # Delete old vocab for these sentences
    from sqlalchemy import delete as sa_delete
    await session.execute(
        sa_delete(VocabularyItem).where(
            VocabularyItem.sentence_id.in_(body.sentence_ids)
        )
    )

    # Extract
    extractor = _get_extractor()
    batch_input = [{"id": s.id, "text": s.text} for s in sentences]
    extracted = await extractor.extract_batch(
        sentences=batch_input,
        definition_lang=body.definition_lang,
    )

    # Persist
    results: dict[str, list[dict]] = {}
    total_words = 0

    for s in sentences:
        words = extracted.get(s.id, [])
        saved: list[dict] = []
        for w in words:
            item = VocabularyItem(
                id=str(uuid.uuid4()),
                sentence_id=s.id,
                word=w["word"],
                lemma=w["lemma"],
                pos=w["pos"],
                definition=w["definition"],
                definition_lang=body.definition_lang,
                cefr_level=w["cefr_level"],
                is_phrase=w["is_phrase"],
                source="llm",
            )
            session.add(item)
            saved.append({
                "id": item.id,
                "word": item.word,
                "lemma": item.lemma,
                "pos": item.pos,
                "definition": item.definition,
                "cefr_level": item.cefr_level,
                "is_phrase": item.is_phrase,
            })
        results[s.id] = saved
        total_words += len(saved)

    await session.commit()

    return {
        "results": results,
        "total_words": total_words,
        "sentences_processed": len(sentences),
    }


@router.get("/", response_model=VocabListResponse)
async def list_vocab(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    cefr_level: str | None = Query(None, description="Filter by CEFR level"),
    pos: str | None = Query(None, description="Filter by part of speech"),
    sentence_id: str | None = Query(None),
    session: AsyncSession = Depends(get_db),
) -> dict:
    """List vocabulary items with optional filters."""
    base_stmt = select(VocabularyItem)

    if cefr_level:
        base_stmt = base_stmt.where(VocabularyItem.cefr_level == cefr_level.upper())
    if pos:
        base_stmt = base_stmt.where(VocabularyItem.pos == pos.lower())
    if sentence_id:
        base_stmt = base_stmt.where(VocabularyItem.sentence_id == sentence_id)

    # Count
    count_stmt = select(func.count()).select_from(base_stmt.subquery())
    count_result = await session.execute(count_stmt)
    total: int = count_result.scalar() or 0

    # Paginate
    stmt = base_stmt.order_by(VocabularyItem.created_at.desc()).offset(offset).limit(limit)
    result = await session.execute(stmt)
    items: list[VocabularyItem] = list(result.scalars().all())

    return {
        "items": [
            {
                "id": v.id,
                "sentence_id": v.sentence_id,
                "word": v.word,
                "lemma": v.lemma,
                "pos": v.pos,
                "definition": v.definition,
                "definition_lang": v.definition_lang,
                "cefr_level": v.cefr_level,
                "is_phrase": v.is_phrase,
                "source": v.source,
                "created_at": v.created_at.isoformat(),
            }
            for v in items
        ],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/{vocab_id}", response_model=dict)
async def get_vocab_item(
    vocab_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Get a single vocabulary item."""
    stmt = select(VocabularyItem).where(VocabularyItem.id == vocab_id)
    result = await session.execute(stmt)
    item: VocabularyItem | None = result.scalar()

    if item is None:
        raise HTTPException(status_code=404, detail="Vocabulary item not found")

    return {
        "id": item.id,
        "sentence_id": item.sentence_id,
        "word": item.word,
        "lemma": item.lemma,
        "pos": item.pos,
        "definition": item.definition,
        "definition_lang": item.definition_lang,
        "cefr_level": item.cefr_level,
        "is_phrase": item.is_phrase,
        "source": item.source,
        "created_at": item.created_at.isoformat(),
    }


@router.delete("/{sentence_id}", response_model=dict)
async def delete_sentence_vocab(
    sentence_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Delete all vocabulary items for a sentence."""
    from sqlalchemy import delete as sa_delete

    result = await session.execute(
        sa_delete(VocabularyItem).where(
            VocabularyItem.sentence_id == sentence_id
        )
    )
    await session.commit()

    return {
        "deleted": result.rowcount,
        "sentence_id": sentence_id,
    }
