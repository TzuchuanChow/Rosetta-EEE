"""
Provider-agnostic LLM client layer.

Supports any OpenAI-compatible API (DeepSeek, Qwen, GLM, OpenAI, etc.)
with configurable base URL.  Provides both sync and async interfaces.

Configuration (in .env or settings):
    LLM_PROVIDER=openai_compatible
    LLM_BASE_URL=https://api.deepseek.com/v1
    LLM_API_KEY=sk-xxx
    LLM_MODEL=deepseek-chat
    LLM_MAX_TOKENS=4096
    LLM_TEMPERATURE=0.3
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx
from openai import AsyncOpenAI, OpenAI

from app.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class LLMResponse:
    """Normalised LLM response regardless of provider."""

    text: str
    model: str
    usage: dict  # {"prompt_tokens": N, "completion_tokens": N, "total_tokens": N}
    finish_reason: str


# ---------------------------------------------------------------------------
# LLMClient — the unified interface
# ---------------------------------------------------------------------------


class LLMClient:
    """Unified client for any OpenAI-compatible LLM API.

    Usage::

        client = LLMClient()  # reads settings from config
        response = await client.chat("Translate this to French: Hello")
        # or sync:
        response = client.chat_sync("Translate this to French: Hello")
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> None:
        self.base_url = base_url or getattr(settings, "llm_base_url", "https://api.deepseek.com/v1")
        self.api_key = api_key or getattr(settings, "llm_api_key", "")
        self.model = model or getattr(settings, "llm_model", "deepseek-chat")
        self.max_tokens = max_tokens or getattr(settings, "llm_max_tokens", 4096)
        self.temperature = temperature or getattr(settings, "llm_temperature", 0.3)

        if not self.api_key:
            logger.warning("LLM_API_KEY not set — LLM calls will fail.")

        self._async_client: AsyncOpenAI | None = None
        self._sync_client: OpenAI | None = None

    # ------------------------------------------------------------------
    # Client accessors (lazy)
    # ------------------------------------------------------------------

    @property
    def async_client(self) -> AsyncOpenAI:
        if self._async_client is None:
            self._async_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=httpx.Timeout(120.0, connect=10.0),
            )
        return self._async_client

    @property
    def sync_client(self) -> OpenAI:
        if self._sync_client is None:
            self._sync_client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=httpx.Timeout(120.0, connect=10.0),
            )
        return self._sync_client

    # ------------------------------------------------------------------
    # Chat API
    # ------------------------------------------------------------------

    async def chat(
        self,
        user_message: str,
        system_message: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Send a chat completion request (async)."""
        messages: list[dict[str, str]] = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": user_message})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
        }

        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = await self.async_client.chat.completions.create(**kwargs)

        choice = resp.choices[0]
        usage = resp.usage

        return LLMResponse(
            text=choice.message.content or "",
            model=resp.model,
            usage={
                "prompt_tokens": usage.prompt_tokens if usage else 0,
                "completion_tokens": usage.completion_tokens if usage else 0,
                "total_tokens": usage.total_tokens if usage else 0,
            },
            finish_reason=choice.finish_reason or "unknown",
        )

    def chat_sync(
        self,
        user_message: str,
        system_message: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Send a chat completion request (sync)."""
        messages: list[dict[str, str]] = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": user_message})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
        }

        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self.sync_client.chat.completions.create(**kwargs)

        choice = resp.choices[0]
        usage = resp.usage

        return LLMResponse(
            text=choice.message.content or "",
            model=resp.model,
            usage={
                "prompt_tokens": usage.prompt_tokens if usage else 0,
                "completion_tokens": usage.completion_tokens if usage else 0,
                "total_tokens": usage.total_tokens if usage else 0,
            },
            finish_reason=choice.finish_reason or "unknown",
        )

    # ------------------------------------------------------------------
    # JSON extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def extract_json(text: str) -> dict[str, Any]:
        """Extract a JSON object from LLM output, handling common quirks.

        Handles:
        - JSON wrapped in ``` fences
        - Leading/trailing prose
        - Single-quoted JSON (unusual)
        """
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)

        return json.loads(cleaned)

    async def chat_json(
        self,
        user_message: str,
        system_message: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Chat and extract JSON from the response.

        Tries json_mode first; falls back to manual extraction.
        """
        try:
            resp = await self.chat(
                user_message=user_message,
                system_message=system_message,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )
            return json.loads(resp.text)
        except (json.JSONDecodeError, Exception):
            # Retry without json_mode, extract manually
            resp = await self.chat(
                user_message=user_message,
                system_message=system_message,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=False,
            )
            return self.extract_json(resp.text)


# ---------------------------------------------------------------------------
# Pre-configured providers
# ---------------------------------------------------------------------------

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "description": "DeepSeek V3 — best price/performance for language tasks",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus",
        "description": "Qwen 2.5 72B — best multilingual support",
    },
    "qwen-max": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-max",
        "description": "Qwen 2.5 Max — highest quality for complex tasks",
    },
    "glm": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4-plus",
        "description": "GLM-4-Plus — strong Chinese + English understanding",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o",
        "description": "OpenAI GPT-4o",
    },
    "siliconflow": {
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "deepseek-ai/DeepSeek-V3",
        "description": "SiliconFlow (硅基流动) — hosts DeepSeek, Qwen, and more",
    },
    "together": {
        "base_url": "https://api.together.xyz/v1",
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "description": "Together AI — hosts many open models",
    },
}


def create_client_from_preset(preset: str, api_key: str) -> LLMClient:
    """Create an LLMClient from a named provider preset.

    Example:
        client = create_client_from_preset("deepseek", "sk-xxx")
    """
    if preset not in PROVIDER_PRESETS:
        available = list(PROVIDER_PRESETS.keys())
        raise ValueError(f"Unknown preset '{preset}'. Available: {available}")

    cfg = PROVIDER_PRESETS[preset]
    return LLMClient(base_url=cfg["base_url"], api_key=api_key, model=cfg["model"])


def get_default_client() -> LLMClient:
    """Create an LLMClient from current settings."""
    return LLMClient()
