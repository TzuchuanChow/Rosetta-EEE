"""FastAPI router for sentence variant generation."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db
from app.models.sentence import Sentence
from app.services.variant_generator import VariantGenerator

router = APIRouter()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class VariantItem(BaseModel):
    type: str  # synonym, simpler, formal, scenario
    text: str


class GenerateVariantsResponse(BaseModel):
    sentence_id: str
    original: str
    variants: list[VariantItem]


class BatchVariantsRequest(BaseModel):
    sentence_ids: list[str] = Field(
        ..., min_length=1, max_length=20,
    )


class BatchVariantsResponse(BaseModel):
    results: dict[str, list[VariantItem]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_generator: VariantGenerator | None = None


def _get_generator() -> VariantGenerator:
    global _generator
    if _generator is None:
        _generator = VariantGenerator()
    return _generator


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/{sentence_id}/variants", response_model=GenerateVariantsResponse)
async def generate_variants(
    sentence_id: str,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Generate 4 variants (synonym, simpler, formal, scenario) for a sentence."""
    stmt = select(Sentence).where(Sentence.id == sentence_id)
    result = await session.execute(stmt)
    sentence: Sentence | None = result.scalar()

    if sentence is None:
        raise HTTPException(status_code=404, detail="Sentence not found")

    generator = _get_generator()
    variants = await generator.generate(sentence.text)

    return {
        "sentence_id": sentence_id,
        "original": sentence.text,
        "variants": [
            {"type": v["type"], "text": v["text"]}
            for v in variants
        ],
    }


@router.post("/batch-variants", response_model=BatchVariantsResponse)
async def batch_generate_variants(
    body: BatchVariantsRequest,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Generate variants for multiple sentences in one LLM call."""
    stmt = select(Sentence).where(Sentence.id.in_(body.sentence_ids))
    result = await session.execute(stmt)
    sentences: list[Sentence] = list(result.scalars().all())

    if not sentences:
        raise HTTPException(status_code=404, detail="No sentences found")

    generator = _get_generator()
    batch_input = [{"id": s.id, "text": s.text} for s in sentences]
    variants_map = await generator.generate_batch(batch_input)

    results: dict[str, list[dict]] = {}
    for s in sentences:
        variants = variants_map.get(s.id, [])
        results[s.id] = [
            {"type": v["type"], "text": v["text"]}
            for v in variants
        ]

    return {"results": results}
