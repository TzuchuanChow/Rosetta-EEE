"""LLM Gateway — standalone FastAPI service for rate-limiting, retry, and
provider fallback across all LLM backends.

Run as:
    uvicorn app.gateway.main:app --host 0.0.0.0 --port 8100

Enabled in docker-compose via ``--profile gateway`` or ``--profile full``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.services.llm_client import PROVIDER_PRESETS, LLMClient

logger = logging.getLogger(__name__)

app = FastAPI(
    title="EVA LLM Gateway",
    version="0.1.0",
    description="Rate-limited, retry-capable LLM proxy with provider fallback.",
)

# ---------------------------------------------------------------------------
# In-memory state (replace with Redis for multi-process)
# ---------------------------------------------------------------------------

_request_timestamps: list[float] = []  # sliding window for rate limiting
_rate_limit: int = 60  # requests per minute
_retry_limit: int = 3
_retry_delay: float = 1.0  # seconds between retries


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class GatewayRequest(BaseModel):
    messages: list[dict[str, str]]
    max_tokens: int = Field(default=1024, ge=1, le=16384)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    provider: str = Field(default="deepseek", description="Provider preset to use")
    fallback_providers: list[str] = Field(
        default_factory=list,
        description="Fallback providers in priority order",
    )


class GatewayResponse(BaseModel):
    text: str
    provider: str
    model: str
    latency_ms: float
    retries: int = 0


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


def _check_rate_limit() -> bool:
    """Simple sliding-window rate limiter (60 req/min per process)."""
    now = time.monotonic()
    window_start = now - 60.0

    # Prune old timestamps
    global _request_timestamps
    _request_timestamps = [t for t in _request_timestamps if t > window_start]

    if len(_request_timestamps) >= _rate_limit:
        return False

    _request_timestamps.append(now)
    return True


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "healthy", "service": "llm-gateway"}


@app.post("/v1/chat/completions", response_model=GatewayResponse)
async def chat_completions(request: GatewayRequest) -> GatewayResponse:
    """Forward a chat completion request through the gateway.

    Applies rate limiting, retry with exponential backoff, and provider
    fallback chain.
    """
    if not _check_rate_limit():
        raise HTTPException(status_code=429, detail="Rate limit exceeded (60 req/min)")

    # Build provider chain: primary + fallbacks
    provider_chain = [request.provider] + request.fallback_providers

    last_error: str | None = None
    total_retries = 0

    for idx, provider_name in enumerate(provider_chain):
        if provider_name not in PROVIDER_PRESETS:
            logger.warning("Unknown provider %s, skipping", provider_name)
            continue

        preset = PROVIDER_PRESETS[provider_name]

        for attempt in range(1 + _retry_limit):
            t0 = time.monotonic()

            try:
                client = LLMClient(
                    base_url=preset["base_url"],
                    model=preset["model"],
                )

                async with httpx.AsyncClient(timeout=120.0) as http:
                    # Use OpenAI-compatible API directly via httpx
                    resp = await http.post(
                        f"{preset['base_url']}/chat/completions",
                        json={
                            "model": preset["model"],
                            "messages": request.messages,
                            "max_tokens": request.max_tokens,
                            "temperature": request.temperature,
                        },
                        headers={
                            "Authorization": f"Bearer {settings.llm_api_key}",
                            "Content-Type": "application/json",
                        },
                    )

                    if resp.status_code == 200:
                        data = resp.json()
                        content = (
                            data.get("choices", [{}])[0]
                            .get("message", {})
                            .get("content", "")
                        )
                        latency = (time.monotonic() - t0) * 1000

                        logger.info(
                            "Gateway: provider=%s model=%s latency=%.0fms retries=%d",
                            provider_name,
                            preset["model"],
                            latency,
                            total_retries,
                        )

                        return GatewayResponse(
                            text=content,
                            provider=provider_name,
                            model=preset["model"],
                            latency_ms=round(latency),
                            retries=total_retries,
                        )

                    # Non-200 — retry or fallback
                    last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    logger.warning(
                        "Provider %s attempt %d/%d: %s",
                        provider_name,
                        attempt + 1,
                        1 + _retry_limit,
                        last_error,
                    )

            except Exception as exc:
                last_error = str(exc)
                logger.warning(
                    "Provider %s attempt %d/%d error: %s",
                    provider_name,
                    attempt + 1,
                    1 + _retry_limit,
                    last_error,
                )

            total_retries += 1

            if attempt < _retry_limit:
                backoff = _retry_delay * (2**attempt)
                await asyncio.sleep(backoff)

        # Exhausted retries for this provider — try next fallback
        logger.warning("Provider %s exhausted, trying next fallback", provider_name)

    raise HTTPException(
        status_code=502,
        detail=f"All providers exhausted. Last error: {last_error}",
    )


@app.get("/stats")
async def stats() -> dict[str, Any]:
    """Return gateway stats (requests in current window)."""
    now = time.monotonic()
    window_start = now - 60.0
    active_requests = sum(1 for t in _request_timestamps if t > window_start)
    return {
        "active_requests_last_minute": active_requests,
        "rate_limit": _rate_limit,
        "retry_limit": _retry_limit,
    }
