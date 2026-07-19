"""Arq worker for GPU training jobs.

Enqueues train_lora.py as a subprocess on a GPU-enabled worker node.
Provides progress tracking via the shared _jobs dict (training_routes.py).
"""

from __future__ import annotations

import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from arq import create_pool
    from arq.connections import RedisSettings
    _HAS_ARQ = True
except ImportError:  # pragma: no cover — arq only available in Docker
    create_pool = None  # type: ignore[assignment]
    RedisSettings = None  # type: ignore[assignment]
    _HAS_ARQ = False

from app.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Redis helpers
# ---------------------------------------------------------------------------


async def _get_redis():
    """Return an arq Redis pool for enqueuing jobs."""
    return await create_pool(RedisSettings.from_dsn(settings.redis_url))


async def enqueue_training(job_id: str, request: dict) -> None:
    """Enqueue a training job via arq."""
    redis = await _get_redis()
    await redis.enqueue_job("run_training_job", job_id, request)
    logger.info("Training job %s enqueued.", job_id)


# ---------------------------------------------------------------------------
# Worker function
# ---------------------------------------------------------------------------


async def run_training_job(ctx: dict, job_id: str, request: dict) -> dict:
    """Execute train_lora.py as a subprocess and update job status.

    This function runs on the GPU worker node.  It updates the shared
    ``_jobs`` dict in ``app.api.training_routes`` so the status endpoint
    can report progress.
    """
    from app.api.training_routes import _jobs

    # Mark as running
    now = datetime.now(timezone.utc).isoformat()
    _jobs[job_id]["status"] = "running"
    _jobs[job_id]["started_at"] = now
    _jobs[job_id]["progress"] = "Starting training..."

    # Build CLI arguments
    project_root = Path(__file__).parent.parent.parent
    script_path = project_root / "training" / "train_lora.py"
    data_path = project_root / request.get("data_path", "data/training_data.json")
    output_dir = project_root / request.get("output_dir", "data/models/lora_adapters")

    cmd = [
        sys.executable,
        str(script_path),
        "--data", str(data_path),
        "--base_model", request.get("base_model", "mistralai/Mistral-7B-Instruct-v0.3"),
        "--output", str(output_dir),
        "--epochs", str(request.get("epochs", 3)),
        "--lr", str(request.get("lr", 2e-4)),
        "--lora_r", str(request.get("lora_r", 16)),
        "--batch_size", str(request.get("batch_size", 4)),
    ]

    if not request.get("use_4bit", True):
        cmd.append("--use_4bit=false")

    logger.info("Running: %s", " ".join(cmd))

    try:
        _jobs[job_id]["progress"] = "Training in progress..."

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=86400,  # 24 hours max
            cwd=str(project_root),
        )

        now = datetime.now(timezone.utc).isoformat()
        _jobs[job_id]["completed_at"] = now

        if result.returncode == 0:
            _jobs[job_id]["status"] = "completed"
            _jobs[job_id]["progress"] = "Training complete"
            # Extract adapter path from stdout (last line)
            for line in result.stdout.strip().split("\n"):
                if "LoRA adapter saved to:" in line:
                    _jobs[job_id]["adapter_path"] = line.split(":")[-1].strip()
            if "eval_loss" in result.stdout:
                _jobs[job_id]["metrics"] = {"eval_loss": "see logs"}
            logger.info("Training job %s completed successfully.", job_id)
        else:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["error"] = result.stderr[-2000:]  # last 2000 chars
            _jobs[job_id]["progress"] = "Training failed"
            logger.error("Training job %s failed: %s", job_id, result.stderr[-500:])

        return {"job_id": job_id, "status": _jobs[job_id]["status"]}

    except subprocess.TimeoutExpired:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["error"] = "Training timed out (24h limit)"
        _jobs[job_id]["progress"] = "Timed out"
        _jobs[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
        logger.error("Training job %s timed out.", job_id)
        return {"job_id": job_id, "status": "failed", "error": "timeout"}

    except Exception:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["error"] = str(sys.exc_info()[1])
        _jobs[job_id]["progress"] = "Training failed with exception"
        _jobs[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
        logger.exception("Training job %s failed with exception.", job_id)
        return {"job_id": job_id, "status": "failed"}


# ---------------------------------------------------------------------------
# Worker settings for arq CLI
# ---------------------------------------------------------------------------


class WorkerSettings:
    """Settings for ``arq app.services.training_worker.WorkerSettings``."""

    if _HAS_ARQ:
        redis_settings = RedisSettings.from_dsn(settings.redis_url)
    functions = [run_training_job]
    max_jobs = 1  # Only one GPU job at a time
    job_timeout = 86400  # 24 hours
