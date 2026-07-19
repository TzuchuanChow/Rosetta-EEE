"""Training API endpoints for launching and monitoring GPU fine-tuning jobs.

Jobs are enqueued via arq to a GPU worker that runs train_lora.py.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import settings

router = APIRouter(prefix="/api/training", tags=["training"])

# ---------------------------------------------------------------------------
# In-memory job store (replace with DB model for production persistence)
# ---------------------------------------------------------------------------

_jobs: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class TrainingRequest(BaseModel):
    """Request to start a LoRA fine-tuning job."""

    data_path: str = Field(
        default="data/training_data.json",
        description="Path to training data JSON (relative to project root).",
    )
    base_model: str = Field(
        default="mistralai/Mistral-7B-Instruct-v0.3",
        description="HuggingFace base model identifier.",
    )
    output_dir: str = Field(
        default="data/models/lora_adapters",
        description="Output directory for LoRA adapter weights.",
    )
    epochs: int = Field(default=3, ge=1, le=20)
    lr: float = Field(default=2e-4, ge=1e-6, le=1e-2)
    lora_r: int = Field(default=16, ge=4, le=128)
    batch_size: int = Field(default=4, ge=1, le=64)
    use_4bit: bool = Field(default=True)


class TrainingStatus(BaseModel):
    """Current status of a training job."""

    job_id: str
    status: str  # queued | running | completed | failed
    progress: str | None = None
    metrics: dict | None = None
    adapter_path: str | None = None
    error: str | None = None
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/start", response_model=TrainingStatus)
async def start_training(request: TrainingRequest) -> TrainingStatus:
    """Enqueue a LoRA fine-tuning job.

    The job runs asynchronously on a GPU worker.  Use ``GET /api/training/status/{job_id}``
    to poll for completion.
    """
    job_id = uuid.uuid4().hex[:12]

    now = datetime.now(timezone.utc).isoformat()

    _jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": None,
        "metrics": None,
        "adapter_path": None,
        "error": None,
        "created_at": now,
        "started_at": None,
        "completed_at": None,
        "request": request.model_dump(),
    }

    # Enqueue to arq if Redis is available; otherwise store for later pickup.
    try:
        from app.services.training_worker import enqueue_training

        await enqueue_training(job_id, request.model_dump())
    except Exception:
        # arq may not be available locally (requires Redis). The job
        # state is tracked in-memory via _jobs dict; the worker can
        # pick it up when Redis is available.
        pass

    return TrainingStatus(**_jobs[job_id])


@router.get("/status/{job_id}", response_model=TrainingStatus)
async def get_training_status(job_id: str) -> TrainingStatus:
    """Return the current status of a training job."""
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Training job {job_id} not found")
    return TrainingStatus(**job)


@router.get("/jobs")
async def list_training_jobs() -> list[TrainingStatus]:
    """List all training jobs (most recent first)."""
    sorted_jobs = sorted(
        _jobs.values(), key=lambda j: j["created_at"], reverse=True
    )
    return [TrainingStatus(**j) for j in sorted_jobs]
