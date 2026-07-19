from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BeforeValidator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _parse_list(value: str | list) -> list[str]:
    """Parse a comma-separated string or pass through a list."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return []


DeployMode = Literal["local", "cloud"]


class Settings(BaseSettings):
    # ── LLM ──────────────────────────────────────────────────────
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_max_tokens: int = 4096
    llm_temperature: float = 0.3
    llm_provider: str = "deepseek"

    # ── LLM Gateway (cloud mode) ─────────────────────────────────
    llm_gateway_url: str = ""  # e.g. "http://llm-gateway:8100"
    llm_gateway_enabled: bool = False

    # ── Deployment mode ──────────────────────────────────────────
    deploy_mode: DeployMode = "local"

    # ── Database & cache ─────────────────────────────────────────
    database_url: str = "sqlite+aiosqlite:///./data/app.db"
    redis_url: str = "redis://localhost:6379"

    # ── ChromaDB ─────────────────────────────────────────────────
    chroma_mode: Literal["embedded", "server"] = "embedded"
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_persist_dir: str = "./data/chroma"

    # ── GPU Trainer ──────────────────────────────────────────────
    gpu_trainer_url: str = ""  # e.g. "http://gpu-trainer:8200"
    gpu_trainer_mode: Literal["local", "remote"] = "local"

    # ── Audio Worker ─────────────────────────────────────────────
    audio_worker_mode: Literal["inline", "arq"] = "inline"

    # ── Directory paths ──────────────────────────────────────────
    data_dir: Path = Path("./data")
    subtitle_dir: Path = Path("./data/subtitles")
    audio_dir: Path = Path("./data/audio")
    screenshot_dir: Path = Path("./data/screenshots")
    model_dir: Path = Path("./data/models")
    export_dir: Path = Path("./data/exports")

    # ── Backend configuration ────────────────────────────────────
    default_backend: str = "fewshot_llm"
    default_pipeline: str = "embed+claude"
    max_fewshot_examples: int = 30

    # ── Embedding & model ────────────────────────────────────────
    embedding_model: str = "all-mpnet-base-v2"
    setfit_min_samples: int = 16
    lora_min_samples: int = 30
    lora_base_model: str = "mistralai/Mistral-7B-Instruct-v0.3"

    # ── Audio / media ────────────────────────────────────────────
    ffmpeg_path: str = "ffmpeg"
    audio_padding_ms: int = 100
    silence_gap_ms: int = 500

    # ── Screenshot ───────────────────────────────────────────────
    screenshot_quality: int = 2
    screenshot_format: str = "jpg"

    # ── TTS languages (comma-separated in .env, parsed to list) ──
    tts_languages: Annotated[list[str], BeforeValidator(_parse_list)] = [
        "fr", "es", "de", "ja", "zh", "it", "pt", "ko"
    ]

    # ── CORS (comma-separated in .env, parsed to list) ───────────
    cors_origins: Annotated[list[str], BeforeValidator(_parse_list)] = [
        "http://localhost:5173", "http://localhost:3000"
    ]

    # ── YouTube / yt-dlp ─────────────────────────────────────────
    yt_dlp_path: str = "yt-dlp"

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
    )

    @model_validator(mode="after")
    def create_directories(self) -> "Settings":
        for field_name in (
            "data_dir", "subtitle_dir", "audio_dir",
            "screenshot_dir", "model_dir", "export_dir",
        ):
            path: Path = getattr(self, field_name)
            path.mkdir(parents=True, exist_ok=True)
        return self

    # ── Derived helpers ──────────────────────────────────────────

    @property
    def is_cloud(self) -> bool:
        return self.deploy_mode == "cloud"

    @property
    def chroma_http_url(self) -> str:
        """URL for connecting to ChromaDB via HTTP client."""
        return f"http://{self.chroma_host}:{self.chroma_port}"


settings = Settings()
