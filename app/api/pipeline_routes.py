"""FastAPI router for pipeline management, execution, and matrix comparison."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.backends.pipeline import PipelineConfig, PipelineResult, create_default_pipelines
from app.backends import BACKEND_REGISTRY, get_backend, create_pipeline_runner
from app.config import settings
from app.db.database import get_db
from app.models.sentence import Sentence

pipeline_router = APIRouter(prefix="/api/pipelines")

# In-memory pipeline store (survives between requests, lost on restart)
_runner = None
_pipelines: dict[str, PipelineConfig] = {}


def _get_runner() -> Any:
    """Get or create the global pipeline runner."""
    global _runner
    if _runner is None:
        _runner = create_pipeline_runner(api_key=None)
    return _runner


# ---------------------------------------------------------------------------
# Request/response models
# ---------------------------------------------------------------------------


class CreatePipelineRequest(BaseModel):
    name: str
    recall_backend: str | None = None
    rank_backend: str
    explain_backend: str | None = None
    recall_k: int = 200


class RunPipelineRequest(BaseModel):
    sentence_ids: list[str]
    n_results: int | None = None


class ComparePipelinesRequest(BaseModel):
    pipeline_names: list[str]
    sentence_ids: list[str]


class MatrixRequest(BaseModel):
    sentence_ids: list[str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@pipeline_router.get("/")
async def list_pipelines():
    """List all registered pipelines."""
    runner = _get_runner()
    names = list(_pipelines.keys())
    configs = [_pipelines[n] for n in names]
    return {
        "pipelines": [
            {
                "name": c.name,
                "recall_backend": c.recall_backend,
                "rank_backend": c.rank_backend,
                "explain_backend": c.explain_backend,
                "recall_k": c.recall_k,
            }
            for c in configs
        ]
    }


@pipeline_router.post("/")
async def create_pipeline(req: CreatePipelineRequest):
    """Create a new pipeline configuration."""
    runner = _get_runner()

    # Validate backends exist
    for backend_name in [req.recall_backend, req.rank_backend, req.explain_backend]:
        if backend_name and backend_name not in BACKEND_REGISTRY:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown backend: {backend_name}. Available: {list(BACKEND_REGISTRY.keys())}",
            )

    config = PipelineConfig(
        name=req.name,
        recall_backend=req.recall_backend,
        rank_backend=req.rank_backend,
        explain_backend=req.explain_backend,
        recall_k=req.recall_k,
    )

    _pipelines[config.name] = config
    runner.create(config)

    return {
        "name": config.name,
        "recall_backend": config.recall_backend,
        "rank_backend": config.rank_backend,
        "explain_backend": config.explain_backend,
        "recall_k": config.recall_k,
    }


@pipeline_router.delete("/{name}")
async def delete_pipeline(name: str):
    """Delete a pipeline configuration."""
    if name not in _pipelines:
        raise HTTPException(status_code=404, detail=f"Pipeline not found: {name}")
    del _pipelines[name]
    return {"message": f"Pipeline '{name}' deleted"}


@pipeline_router.post("/{name}/run")
async def run_pipeline(name: str, req: RunPipelineRequest, db: AsyncSession = Depends(get_db)):
    """Run a pipeline on the given sentences."""
    runner = _get_runner()

    if name not in _pipelines:
        raise HTTPException(status_code=404, detail=f"Pipeline not found: {name}")

    # Load sentences from DB
    stmt = select(Sentence).where(Sentence.id.in_(req.sentence_ids))
    result = await db.execute(stmt)
    sentences_db = result.scalars().all()

    if not sentences_db:
        raise HTTPException(status_code=404, detail="No sentences found")

    sentences = [{"id": s.id, "text": s.text} for s in sentences_db]

    try:
        result = await runner.run(name, sentences, n_results=req.n_results)
        return {
            "pipeline_name": result.pipeline_name,
            "sentences": [
                {
                    "sentence_id": s.sentence_id,
                    "text": s.text,
                    "score": s.score,
                    "explanation": s.explanation,
                }
                for s in result.sentences
            ],
            "metadata": result.metadata,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@pipeline_router.post("/compare")
async def compare_pipelines(req: ComparePipelinesRequest, db: AsyncSession = Depends(get_db)):
    """Compare multiple pipelines on the same sentences."""
    runner = _get_runner()

    # Validate pipelines exist
    for name in req.pipeline_names:
        if name not in _pipelines:
            raise HTTPException(status_code=404, detail=f"Pipeline not found: {name}")

    # Load sentences
    stmt = select(Sentence).where(Sentence.id.in_(req.sentence_ids))
    result = await db.execute(stmt)
    sentences_db = result.scalars().all()

    sentences = [{"id": s.id, "text": s.text} for s in sentences_db]

    try:
        results = await runner.compare(req.pipeline_names, sentences)
        return {
            name: {
                "pipeline_name": r.pipeline_name,
                "sentences": [
                    {"sentence_id": s.sentence_id, "text": s.text, "score": s.score, "explanation": s.explanation}
                    for s in r.sentences
                ],
                "metadata": r.metadata,
            }
            for name, r in results.items()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@pipeline_router.post("/matrix")
async def run_matrix(req: MatrixRequest, db: AsyncSession = Depends(get_db)):
    """Run all pipelines and return a comparison matrix."""
    runner = _get_runner()

    # Load sentences
    stmt = select(Sentence).where(Sentence.id.in_(req.sentence_ids))
    result = await db.execute(stmt)
    sentences_db = result.scalars().all()

    sentences = [{"id": s.id, "text": s.text} for s in sentences_db]

    try:
        results = await runner.matrix(sentences, n_results=20)
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
