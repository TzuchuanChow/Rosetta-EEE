from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.annotation_routes import annotation_router
from app.api.audio_routes import audio_router
from app.api.backend_routes import backend_router
from app.api.export_routes import export_router
from app.api.media_routes import media_router
from app.api.pipeline_routes import pipeline_router
from app.api.evaluation_routes import router as evaluation_router
from app.api.grammar_routes import router as grammar_router
from app.api.variant_routes import router as variant_router
from app.api.vocab_routes import router as vocab_router
from app.api.progress_routes import router as progress_router
from app.api.sentence_routes import router as sentence_router
from app.api.training_routes import router as training_router
from app.api.upload_routes import upload_router
from app.config import settings
from app.db.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    # Startup
    await init_db()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.subtitle_dir.mkdir(parents=True, exist_ok=True)
    settings.audio_dir.mkdir(parents=True, exist_ok=True)
    settings.screenshot_dir.mkdir(parents=True, exist_ok=True)
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    settings.export_dir.mkdir(parents=True, exist_ok=True)

    yield

    # Shutdown: nothing to clean up currently


app = FastAPI(
    title="Evangelion English Exploration",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(upload_router, prefix="/api/upload", tags=["upload"])
app.include_router(annotation_router, prefix="/api/annotations", tags=["annotations"])
app.include_router(audio_router, prefix="/api/audio", tags=["audio"])
app.include_router(media_router, prefix="/api/media", tags=["media"])
app.include_router(pipeline_router, prefix="/api/pipelines", tags=["pipelines"])
app.include_router(export_router, prefix="/api/export", tags=["export"])
app.include_router(backend_router, prefix="/api/backends", tags=["backends"])
app.include_router(evaluation_router, prefix="/api/evaluation", tags=["evaluation"])
app.include_router(grammar_router, prefix="/api/grammar", tags=["grammar"])
app.include_router(variant_router, prefix="/api/sentences", tags=["variants"])
app.include_router(vocab_router, prefix="/api/vocab", tags=["vocabulary"])
app.include_router(progress_router, prefix="/api/progress", tags=["progress"])
app.include_router(sentence_router, prefix="/api/sentences", tags=["sentences"])
app.include_router(training_router, prefix="/api/training", tags=["training"])


@app.get("/")
async def root():
    return {"status": "ok", "app": "Evangelion English Exploration"}


@app.get("/health")
async def health():
    return {"status": "healthy"}
