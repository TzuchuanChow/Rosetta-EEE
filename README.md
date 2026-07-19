# Evangelion English Exploration

AI-powered English learning tool. Scores subtitle sentences by "worth learning" value, learns your personal criteria from annotations.

## Features

- **5 Learning Features**: CEFR difficulty grading (A1–C2), SM-2 spaced repetition, vocabulary extraction with dictionary definitions, sentence variant generation, grammar pattern annotation
- **4 Scoring Backends**: Few-Shot LLM (A), Embedding+Rerank (B), SetFit (C), LoRA fine-tune (D)
- **Pipeline Matrix**: 8 preset combinations — compare backends side-by-side
- **Audio Extraction**: Extract clips from video, stitch with silence gaps, EBU R128 normalization
- **Translation + TTS**: 23 languages with neural TTS (edge-tts)
- **Context Summaries**: Scene-level context for each sentence
- **Export**: CSV, JSON, Anki flashcards (genanki)

## Architecture

All services support **local** and **cloud** deployment via `DEPLOY_MODE`.

```
Web Server (FastAPI) ──▶ Redis/arq ──▶ GPU Trainer (optional)
       │
       ├── ChromaDB (embedded or server)
       ├── Audio Worker (inline or arq)
       └── LLM Gateway (direct or proxy)
```

| Service | Local Mode | Cloud Mode | Config Key |
|---------|-----------|------------|------------|
| **Web Server** | `docker compose up backend` | Standalone container | `DEPLOY_MODE` |
| **ChromaDB** | Embedded (in-process) | HTTP server | `CHROMA_MODE` |
| **Redis/arq** | `docker compose up redis worker` | Cloud Redis | `REDIS_URL` |
| **Audio Worker** | Inline (sync) or arq worker | arq worker | `AUDIO_WORKER_MODE` |
| **GPU Trainer** | arq subprocess on local GPU | Remote HTTP | `GPU_TRAINER_MODE` |
| **LLM Gateway** | Direct API calls | Gateway service | `LLM_GATEWAY_ENABLED` |

See [PROJECT_MANUAL.md](PROJECT_MANUAL.md) for detailed internals.

## Quick Start

### Prerequisites

- Python 3.14.3 (`.python-version`)
- ffmpeg
- Redis (for background jobs)

### Local Development

```bash
# Backend
pip install -r requirements.txt
python -m spacy download en_core_web_md

# Environment
cp .env.example .env
# Edit .env with your LLM API key and model

# Start Redis
docker compose up -d redis

# Run web server
uvicorn app.main:app --reload

# Frontend (separate terminal)
cd frontend && npm install && npm run dev
```

### Docker

```bash
# Core services (backend + redis + worker + frontend)
docker compose up -d

# With GPU training
docker compose --profile gpu up -d

# Full stack (chromadb + llm-gateway + trainer)
docker compose --profile full up -d
```

### Cloud Deployment

Set in `.env`:
```env
DEPLOY_MODE=cloud
REDIS_URL=redis://<cloud-redis>:6379
CHROMA_MODE=server
CHROMA_HOST=<chromadb-host>
GPU_TRAINER_URL=http://<gpu-instance>:8200
LLM_GATEWAY_URL=http://<gateway>:8100
```

## LLM Configuration

Uses OpenAI-compatible SDK. Zero Anthropic dependencies.

Supported providers: **DeepSeek, Qwen/Qwen-Max, GLM, OpenAI, SiliconFlow, Together**.

```env
LLM_PROVIDER=deepseek
LLM_BASE_URL=https://your-api/compatible-mode/v1
LLM_API_KEY=sk-...
LLM_MODEL=your-model
```

## Project Structure

```
app/
├── api/          # FastAPI routes (10 routers)
├── backends/     # Scoring backends A/B/C/D
├── gateway/      # LLM Gateway (rate limit/retry/fallback)
├── models/       # SQLAlchemy models (10 tables)
├── services/     # Business logic
└── config.py     # Pydantic settings (dual-mode)
training/
└── train_lora.py # Standalone GPU training
tests/
└── test_e2e.py   # 63 tests
```

## Tech Stack

Python 3.14 · FastAPI · React 19 + Vite · SQLite + SQLAlchemy · ChromaDB · Redis + arq · spaCy · Sentence Transformers · ffmpeg-python · edge-tts · SetFit · LoRA/QLoRA · Docker Compose

## Testing

```bash
python -m pytest tests/test_e2e.py -v
```
