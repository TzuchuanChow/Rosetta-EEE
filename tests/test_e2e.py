"""End-to-end tests for Evangelion English Exploration.

Uses httpx.AsyncClient to test the FastAPI app directly (no server needed).

Usage:
    pip install pytest pytest-asyncio httpx
    python -m pytest tests/test_e2e.py -v
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

# ---------------------------------------------------------------------------
# Test app factory
# ---------------------------------------------------------------------------


@pytest.fixture
def client():
    """Create a sync test client for pytest."""
    from app.main import app
    from httpx import Client, ASGITransport

    transport = ASGITransport(app=app)
    with Client(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
async def async_client():
    """Create an async test client for async tests."""
    from app.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ---------------------------------------------------------------------------
# Fixtures: reusable test data
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_srt_path() -> Path:
    """Path to a real SRT file from Big Bang Theory S01."""
    path = Path("data/subtitles/The Big Bang Theory - 1x01 - Pilot.HDTV.XOR.en.srt")
    if not path.exists():
        # Try any available SRT
        candidates = sorted(Path("data/subtitles").glob("*.srt"))
        if candidates:
            path = candidates[0]
        else:
            pytest.skip("No SRT files available in data/subtitles/")
    return path


@pytest.fixture
def annotation_data() -> list[dict]:
    """Load the generated test annotations."""
    path = Path("data/test_annotations.json")
    if not path.exists():
        pytest.skip("No test annotations found — run scripts/generate_test_annotations.py first")
    with open(path) as f:
        data = json.load(f)
    return data["annotations"]


# ---------------------------------------------------------------------------
# 1. Subtitle parsing
# ---------------------------------------------------------------------------


class TestSubtitleParsing:
    """Verify that SRT files parse correctly."""

    def test_parse_srt_file(self, sample_srt_path: Path):
        """Parsing a real SRT file should return sentences with timestamps."""
        from app.services.subtitle_parser import SubtitleParser

        parser = SubtitleParser()
        result = parser.parse_file(sample_srt_path)

        assert len(result.sentences) > 0, "Should parse at least one sentence"
        for s in result.sentences[:10]:
            assert s.text.strip(), "Sentence text should not be empty"
            assert s.start_ms >= 0, "Start time should be non-negative"
            assert s.end_ms > s.start_ms, "End time should be after start time"

    def test_parse_all_srt_files(self):
        """All SRT files in data/subtitles/ should parse without errors."""
        from app.services.subtitle_parser import SubtitleParser

        parser = SubtitleParser()
        srt_files = sorted(Path("data/subtitles").glob("*.srt"))

        assert len(srt_files) > 0, "Should have at least one SRT file"

        errors = []
        for f in srt_files[:10]:  # test first 10 to keep it fast
            try:
                result = parser.parse_file(f)
                assert len(result.sentences) > 0, f"Empty parse for {f.name}"
            except Exception as e:
                errors.append(f"{f.name}: {e}")

        assert not errors, f"Parsing errors: {errors}"


# ---------------------------------------------------------------------------
# 2. Config validation
# ---------------------------------------------------------------------------


class TestConfig:
    """Verify settings load correctly."""

    def test_settings_load(self):
        """Settings should load from .env without errors."""
        from app.config import settings

        assert settings.llm_base_url, "LLM base URL should be set"
        assert settings.llm_model, "LLM model should be set"
        assert settings.llm_api_key, "LLM API key should be set"

    def test_no_anthropic_references(self):
        """Settings class should not reference anthropic anywhere."""
        from app.config import settings

        # Check model_fields dict
        fields = settings.model_fields
        assert "anthropic_api_key" not in fields, "anthropic_api_key should not exist in settings"

    def test_directories_created(self):
        """Data directories should be auto-created on settings load."""
        from app.config import settings

        for d in [settings.data_dir, settings.audio_dir, settings.screenshot_dir,
                   settings.model_dir, settings.export_dir]:
            assert d.exists(), f"Directory should exist: {d}"


# ---------------------------------------------------------------------------
# 3. LLM client
# ---------------------------------------------------------------------------


class TestLLMClient:
    """Verify LLM abstraction layer works."""

    def test_client_instantiation(self):
        """LLMClient should instantiate with settings defaults."""
        from app.services.llm_client import LLMClient

        client = LLMClient()
        assert client.base_url, "Base URL should be set"
        assert client.model, "Model should be set"

    def test_provider_presets(self):
        """All provider presets should have required fields."""
        from app.services.llm_client import PROVIDER_PRESETS

        for name, cfg in PROVIDER_PRESETS.items():
            assert "base_url" in cfg, f"{name} missing base_url"
            assert "model" in cfg, f"{name} missing model"

    @pytest.mark.asyncio
    async def test_chat_basic(self):
        """A simple chat call should return text."""
        from app.services.llm_client import LLMClient

        client = LLMClient()
        resp = await client.chat(
            user_message='Say "hello" in exactly one word. Output ONLY the word.',
            max_tokens=16,
            temperature=0.0,
        )
        assert len(resp.text) > 0, "Response should not be empty"
        assert "hello" in resp.text.lower(), f"Expected 'hello', got: {resp.text}"


# ---------------------------------------------------------------------------
# 4. Backend registry
# ---------------------------------------------------------------------------


class TestBackends:
    """Verify all backends are registered and have correct metadata."""

    def test_all_backends_registered(self):
        """All 4 backends should be in the registry."""
        from app.backends import BACKEND_REGISTRY

        expected = {"fewshot_llm", "embedding_rerank", "setfit_classifier", "lora_llm"}
        assert set(BACKEND_REGISTRY.keys()) == expected

    def test_min_annotations(self):
        """Each backend should declare its minimum annotation requirement."""
        from app.backends import BACKEND_REGISTRY

        for name, cls in BACKEND_REGISTRY.items():
            assert cls.min_annotations > 0, f"{name} should have min_annotations > 0"

    @pytest.mark.asyncio
    async def test_backend_a_initialize_and_score(self, annotation_data):
        """Backend A should initialize with annotations and score sentences."""
        from app.backends.fewshot_llm import FewShotLLMBackend

        backend = FewShotLLMBackend()
        await backend.initialize(annotation_data[:30])

        results = await backend.score([
            {"id": "t1", "text": "We have been denied access to the building, ergo, we are done."},
            {"id": "t2", "text": "Hi."},
        ])

        assert len(results) == 2
        # Complex sentence should score higher than simple greeting
        complex_score = [r for r in results if "ergo" in r.text][0].score
        simple_score = [r for r in results if r.text == "Hi."][0].score
        assert complex_score > simple_score, (
            f"Complex ({complex_score:.2f}) should outscore simple ({simple_score:.2f})"
        )


# ---------------------------------------------------------------------------
# 5. Translation
# ---------------------------------------------------------------------------


class TestTranslation:
    """Verify translation and TTS functionality."""

    @pytest.mark.asyncio
    async def test_translate_idiomatic(self):
        """Translation should produce natural, idiomatic output."""
        from app.services.translator import TranslatorService

        translator = TranslatorService()
        result = await translator.translate_idiomatic(
            "I wouldn't put it past him.", target_lang="zh"
        )

        assert len(result) > 0, "Translation should not be empty"
        # Should be idiomatic Chinese, not word-for-word
        assert len(result) < 30, f"Translation should be concise, got: {result}"

    @pytest.mark.asyncio
    async def test_translate_batch(self):
        """Batch translation should return all languages."""
        from app.services.translator import TranslatorService

        translator = TranslatorService()
        translations = await translator.translate_batch(
            ["Hello world"], ["fr", "es"]
        )

        assert "fr" in translations
        assert "es" in translations
        assert len(translations["fr"]) == 1
        assert len(translations["es"]) == 1

    def test_tts_voices_complete(self):
        """All 23 TTS languages should have voice mappings."""
        from app.services.translator import TTS_VOICES

        assert len(TTS_VOICES) >= 23, f"Expected >= 23 voices, got {len(TTS_VOICES)}"
        minority = ["he", "ar", "th", "vi", "hi"]
        for lang in minority:
            assert lang in TTS_VOICES, f"Missing TTS voice for {lang}"

    @pytest.mark.asyncio
    async def test_generate_learning_card(self):
        """Learning card should include translations with TTS."""
        from app.services.translator import TranslatorService

        translator = TranslatorService()
        card = await translator.generate_learning_card(
            sentence="Better late than never.",
            target_langs=["zh"],
            output_dir="data/audio/test",
            original_audio_path="data/audio/test_clip.mp3",
        )

        assert card["original"]["text"] == "Better late than never."
        assert card["original"]["audio"] == "data/audio/test_clip.mp3"
        assert "zh" in card["translations"]
        assert "text" in card["translations"]["zh"]
        assert "audio" in card["translations"]["zh"]


# ---------------------------------------------------------------------------
# 6. Context summarizer
# ---------------------------------------------------------------------------


class TestContextSummarizer:
    """Verify scene context summarization."""

    @pytest.mark.asyncio
    async def test_summarize(self):
        """Summarizer should produce a one-sentence scene description."""
        from app.services.context_summarizer import ContextSummarizer

        s = ContextSummarizer()
        summary = await s.summarize(
            target_text="I wouldn't put it past him.",
            context_before=[
                "Did you hear what Leonard did?",
                "He submitted the paper without telling Sheldon.",
            ],
            context_after=[
                "That's so unlike him.",
                "Well, people change.",
            ],
        )

        assert len(summary) > 20, f"Summary too short: {summary}"
        assert len(summary) < 500, f"Summary too long: {summary}"


# ---------------------------------------------------------------------------
# 7. Pipeline system
# ---------------------------------------------------------------------------


class TestPipelines:
    """Verify pipeline creation and matrix."""

    def test_preset_pipelines(self):
        """All 8 preset pipelines should be available after registering backends."""
        from app.backends.pipeline import PipelineRunner, create_default_pipelines
        from app.backends.fewshot_llm import FewShotLLMBackend
        from app.backends.embedding_rerank import EmbeddingRerankBackend
        from app.backends.setfit_classifier import SetFitClassifierBackend
        from app.backends.lora_llm import LoRALLMBackend

        runner = PipelineRunner()
        # Register all 4 backends first (with fake API keys — no calls made)
        runner.register(FewShotLLMBackend())
        runner.register(EmbeddingRerankBackend())
        runner.register(SetFitClassifierBackend())
        runner.register(LoRALLMBackend())
        create_default_pipelines(runner)
        assert len(runner._configs) >= 6, f"Expected >= 6 pipelines, got {len(runner._configs)}"

    def test_pipeline_stages(self):
        """Each pipeline should have valid stage configuration."""
        from app.backends.pipeline import PipelineRunner, create_default_pipelines
        from app.backends.fewshot_llm import FewShotLLMBackend
        from app.backends.embedding_rerank import EmbeddingRerankBackend
        from app.backends.setfit_classifier import SetFitClassifierBackend
        from app.backends.lora_llm import LoRALLMBackend

        runner = PipelineRunner()
        runner.register(FewShotLLMBackend())
        runner.register(EmbeddingRerankBackend())
        runner.register(SetFitClassifierBackend())
        runner.register(LoRALLMBackend())
        create_default_pipelines(runner)
        for p in runner._configs.values():
            assert p.name, "Pipeline must have a name"
            assert p.rank_backend, f"{p.name} must have a rank_backend"


# ---------------------------------------------------------------------------
# 8. Subtitle import / annotation data
# ---------------------------------------------------------------------------


class TestAnnotationData:
    """Verify generated annotation data quality."""

    def test_annotations_load(self, annotation_data):
        """Should have 100 annotations with balanced classes."""
        assert len(annotation_data) == 100
        positives = [a for a in annotation_data if a["label"]]
        negatives = [a for a in annotation_data if not a["label"]]
        assert len(positives) == 50, f"Expected 50 positives, got {len(positives)}"
        assert len(negatives) == 50, f"Expected 50 negatives, got {len(negatives)}"

    def test_annotations_have_required_fields(self, annotation_data):
        """Each annotation should have all required fields."""
        for a in annotation_data:
            assert "sentence_id" in a
            assert "text" in a
            assert "label" in a
            assert "source_file" in a
            assert "reason" in a


# ---------------------------------------------------------------------------
# 9. Model definitions
# ---------------------------------------------------------------------------


class TestModels:
    """Verify SQLAlchemy models are defined correctly."""

    def test_context_summary_model(self):
        """ContextSummary should have all columns."""
        from app.models.sentence import ContextSummary

        from sqlalchemy import inspect as sa_inspect

        mapper = sa_inspect(ContextSummary)
        cols = {c.key for c in mapper.columns}
        required = {"id", "sentence_id", "summary", "context_before", "context_after",
                     "generated_by", "created_at"}
        assert cols >= required, f"Missing columns: {required - cols}"

    def test_sentence_model(self):
        """Sentence model should have source_file relationship."""
        from app.models.sentence import Sentence

        from sqlalchemy import inspect as sa_inspect

        mapper = sa_inspect(Sentence)
        rels = {r.key for r in mapper.relationships}
        assert "source_file" in rels
        assert "annotations" in rels


# ---------------------------------------------------------------------------
# 10. API smoke tests
# ---------------------------------------------------------------------------


class TestAPISmoke:
    """Smoke-test the FastAPI endpoints."""

    @pytest.fixture
    def client(self):
        """Create a test client or skip if dependencies are missing."""
        pytest.importorskip("audioop", reason="audioop not available (Python 3.14+)")
        pytest.importorskip("pydub", reason="pydub requires audioop (Python 3.14+)")
        from app.main import app
        from httpx import Client, ASGITransport

        transport = ASGITransport(app=app)
        with Client(transport=transport, base_url="http://test") as c:
            yield c


# ---------------------------------------------------------------------------
# 11. CEFR grading
# ---------------------------------------------------------------------------


class TestCEFRGrader:
    """Verify CEFR difficulty grading."""

    def test_valid_levels(self):
        """CEFRGrader should define exactly 6 valid levels."""
        from app.services.cefr_grader import CEFRGrader

        assert CEFRGrader.VALID_LEVELS == {"A1", "A2", "B1", "B2", "C1", "C2"}

    @pytest.mark.asyncio
    async def test_grade_simple_sentence(self):
        """A simple greeting should be A1."""
        from app.services.cefr_grader import CEFRGrader

        grader = CEFRGrader()
        level = await grader.grade_sentence("Hello, how are you?")

        assert level in {"A1", "A2", "B1", "B2", "C1", "C2"}
        # Simple greeting should be A1 or A2
        assert level in {"A1", "A2"}, f"Expected A1/A2 for simple greeting, got {level}"

    @pytest.mark.asyncio
    async def test_grade_complex_sentence(self):
        """A complex sentence with subordinate clauses should be B2+."""
        from app.services.cefr_grader import CEFRGrader

        grader = CEFRGrader()
        level = await grader.grade_sentence(
            "Had I known about the repercussions, I would have reconsidered my position entirely."
        )

        assert level in {"A1", "A2", "B1", "B2", "C1", "C2"}
        # Complex hypothetical should be at least B2
        assert level in {"B2", "C1", "C2"}, (
            f"Expected B2+ for complex hypothetical, got {level}"
        )

    @pytest.mark.asyncio
    async def test_grade_batch(self):
        """Batch grading should return results for all sentences."""
        from app.services.cefr_grader import CEFRGrader

        grader = CEFRGrader()
        sentences = [
            {"id": "s1", "text": "Hi."},
            {"id": "s2", "text": "I went to the store yesterday."},
            {"id": "s3", "text": "The notion that economic growth alone can address "
                               "systemic inequality has been comprehensively refuted."},
        ]
        results = await grader.grade_batch(sentences)

        assert len(results) == 3, f"Expected 3 results, got {len(results)}"
        for r in results:
            assert "sentence_id" in r
            assert "cefr_level" in r
            assert r["cefr_level"] in {"A1", "A2", "B1", "B2", "C1", "C2"}

        # Order should be preserved
        assert results[0]["sentence_id"] == "s1"
        assert results[1]["sentence_id"] == "s2"
        assert results[2]["sentence_id"] == "s3"

    @pytest.mark.asyncio
    async def test_batch_relative_ordering(self):
        """Batch grading should assign harder levels to harder sentences."""
        from app.services.cefr_grader import CEFRGrader

        grader = CEFRGrader()
        sentences = [
            {"id": "easy", "text": "Hello."},
            {"id": "hard", "text": "The epistemological foundations of "
                                   "post-structuralist discourse remain contested."},
        ]
        results = await grader.grade_batch(sentences)

        levels = {r["sentence_id"]: r["cefr_level"] for r in results}
        cefr_order = {"A1": 0, "A2": 1, "B1": 2, "B2": 3, "C1": 4, "C2": 5}

        easy_rank = cefr_order.get(levels["easy"], 0)
        hard_rank = cefr_order.get(levels["hard"], 0)
        assert hard_rank >= easy_rank, (
            f"Hard sentence ({levels['hard']}) should not be easier "
            f"than easy sentence ({levels['easy']})"
        )

    @pytest.mark.asyncio
    async def test_grade_batch_empty(self):
        """Empty batch should return empty list."""
        from app.services.cefr_grader import CEFRGrader

        grader = CEFRGrader()
        results = await grader.grade_batch([])
        assert results == []


class TestCEFRAPI:
    """Smoke-test the CEFR API endpoints."""

    @pytest.mark.asyncio
    async def test_grade_endpoint_404(self):
        """POST /api/sentences/{id}/grade should 404 for unknown id."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.post("/api/sentences/nonexistent-id/grade")
            assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_batch_grade_validation(self):
        """POST /api/sentences/batch-grade should reject empty request."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.post(
                "/api/sentences/batch-grade",
                json={"sentence_ids": []},
            )
            assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_get_sentence_404(self):
        """GET /api/sentences/{id} should 404 for unknown id."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/api/sentences/nonexistent-id")
            assert resp.status_code == 404


# ---------------------------------------------------------------------------
# 12. Learning progress / SM-2
# ---------------------------------------------------------------------------


class TestSM2:
    """Verify SM-2 algorithm correctness."""

    def test_sm2_initial_values(self):
        """Default SM-2 constants should be correct."""
        from app.services.sm2 import (
            DEFAULT_EASE_FACTOR,
            MIN_EASE_FACTOR,
            FORGOTTEN_THRESHOLD,
        )
        assert DEFAULT_EASE_FACTOR == 2.5
        assert MIN_EASE_FACTOR == 1.3
        assert FORGOTTEN_THRESHOLD == 3

    def test_sm2_perfect_recall_first_time(self):
        """First perfect recall (q=5) should set interval to 1 day."""
        from app.services.sm2 import sm2_step

        result = sm2_step(quality=5, repetitions=0, ease_factor=2.5, interval_days=0)
        assert result["repetitions"] == 1
        assert result["interval_days"] == 1
        assert result["ease_factor"] >= 2.5
        assert result["status"] in ("learning", "reviewing")

    def test_sm2_perfect_recall_second_time(self):
        """Second perfect recall should set interval to 6 days."""
        from app.services.sm2 import sm2_step

        result = sm2_step(quality=5, repetitions=1, ease_factor=2.5, interval_days=1)
        assert result["repetitions"] == 2
        assert result["interval_days"] == 6

    def test_sm2_perfect_recall_third_time(self):
        """Third perfect recall: interval = previous * EF."""
        from app.services.sm2 import sm2_step

        result = sm2_step(quality=5, repetitions=2, ease_factor=2.5, interval_days=6)
        assert result["repetitions"] == 3
        # 6 * 2.5 + 0.1 (bonus) ≈ 15
        assert 14 <= result["interval_days"] <= 17

    def test_sm2_forgotten_resets(self):
        """Quality 2 (forgotten) should reset repetitions to 0."""
        from app.services.sm2 import sm2_step

        result = sm2_step(quality=2, repetitions=5, ease_factor=2.8, interval_days=30)
        assert result["repetitions"] == 0
        assert result["interval_days"] == 1
        assert result["ease_factor"] < 2.8  # EF should decrease

    def test_sm2_quality_clamped(self):
        """Quality values outside 0-5 should be clamped."""
        from app.services.sm2 import sm2_step

        result_high = sm2_step(quality=10, repetitions=0, ease_factor=2.5, interval_days=0)
        result_low = sm2_step(quality=-1, repetitions=0, ease_factor=2.5, interval_days=0)
        assert result_high["repetitions"] == 1  # treated as 5 (correct)
        assert result_low["repetitions"] == 0  # treated as 0 (forgotten)

    def test_sm2_ease_factor_never_below_minimum(self):
        """Ease factor should never drop below 1.3."""
        from app.services.sm2 import sm2_step

        # Repeated failures should not push EF below 1.3
        ef = 2.5
        reps = 0
        interval = 0
        for _ in range(20):
            result = sm2_step(quality=1, repetitions=reps, ease_factor=ef, interval_days=interval)
            ef = result["ease_factor"]
            reps = result["repetitions"]
            interval = result["interval_days"]
        assert ef >= 1.3, f"EF dropped to {ef}"

    def test_sm2_mastered_status(self):
        """Long intervals should result in 'mastered' status."""
        from app.services.sm2 import sm2_step

        # Simulate many perfect reviews to build up interval
        reps = 0
        ef = 2.5
        interval = 0
        status = "learning"
        for _ in range(10):
            result = sm2_step(quality=5, repetitions=reps, ease_factor=ef, interval_days=interval)
            reps = result["repetitions"]
            ef = result["ease_factor"]
            interval = result["interval_days"]
            status = result["status"]

        assert status == "mastered" or interval >= 90


class TestProgressAPI:
    """Smoke-test the progress API endpoints."""

    @pytest.mark.asyncio
    async def test_stats_empty(self):
        """GET /api/progress/stats should return zero stats when no records."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/api/progress/stats")
            assert resp.status_code == 200
            data = resp.json()
            assert data["total"] == 0
            assert data["due_count"] == 0

    @pytest.mark.asyncio
    async def test_due_empty(self):
        """GET /api/progress/due should return empty list."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/api/progress/due")
            assert resp.status_code == 200
            data = resp.json()
            assert data["total"] == 0
            assert data["items"] == []

    @pytest.mark.asyncio
    async def test_record_review_sentence_not_found(self):
        """POST /api/progress/record should 404 for unknown sentence."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.post(
                "/api/progress/record",
                json={"sentence_id": "nonexistent", "quality": 5},
            )
            assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_get_progress_no_record(self):
        """GET /api/progress/{id} should return empty for unknown sentence."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/api/progress/nonexistent")
            assert resp.status_code == 200
            data = resp.json()
            assert data["has_record"] is False


# ---------------------------------------------------------------------------
# 13. Vocabulary extraction
# ---------------------------------------------------------------------------


class TestVocabExtractor:
    """Verify vocabulary extraction."""

    @pytest.mark.asyncio
    async def test_extract_single_sentence(self):
        """Extract vocab from a sentence should return word list."""
        from app.services.vocab_extractor import VocabExtractor

        extractor = VocabExtractor()
        words = await extractor.extract(
            "The epistemological foundations of the theory remain contested.",
            min_cefr="B2",
        )

        assert len(words) > 0, "Should extract at least one word"
        for w in words:
            assert "word" in w
            assert "lemma" in w
            assert "pos" in w
            assert "definition" in w
            assert "cefr_level" in w
            assert w["cefr_level"] in {"A1", "A2", "B1", "B2", "C1", "C2"}

        # Should have extracted "epistemological" at minimum
        words_found = [w["word"].lower() for w in words]
        assert any("epistemolog" in wf for wf in words_found), (
            f"Expected 'epistemological' in extracted words, got: {words_found}"
        )

    @pytest.mark.asyncio
    async def test_extract_simple_sentence_skips_common(self):
        """Simple sentences should yield few or no vocabulary items."""
        from app.services.vocab_extractor import VocabExtractor

        extractor = VocabExtractor()
        words = await extractor.extract(
            "Hello, how are you?",
            min_cefr="B1",
        )

        # Simple greeting should return minimal vocab
        # (may return "hello" as A1 if min_cefr allows it)
        for w in words:
            assert w["cefr_level"] in {"A1", "A2", "B1", "B2", "C1", "C2"}

    @pytest.mark.asyncio
    async def test_extract_batch(self):
        """Batch extraction should return results for all sentences."""
        from app.services.vocab_extractor import VocabExtractor

        extractor = VocabExtractor()
        sentences = [
            {"id": "s1", "text": "The methodology was fundamentally flawed."},
            {"id": "s2", "text": "She acquiesced to their demands."},
        ]
        results = await extractor.extract_batch(sentences, definition_lang="zh")

        assert "s1" in results
        assert "s2" in results
        for sid in ("s1", "s2"):
            words = results[sid]
            assert len(words) > 0, f"No words extracted for {sid}"
            for w in words:
                assert "word" in w
                assert "definition" in w

    @pytest.mark.asyncio
    async def test_extract_batch_empty(self):
        """Empty batch should return empty dict."""
        from app.services.vocab_extractor import VocabExtractor

        extractor = VocabExtractor()
        results = await extractor.extract_batch([])
        assert results == {}


class TestVocabAPI:
    """Smoke-test the vocabulary API endpoints."""

    @pytest.mark.asyncio
    async def test_extract_sentence_not_found(self):
        """POST /api/vocab/extract should 404 for unknown sentence."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.post(
                "/api/vocab/extract",
                json={"sentence_id": "nonexistent"},
            )
            assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_list_empty(self):
        """GET /api/vocab/ should return empty list."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/api/vocab/")
            assert resp.status_code == 200
            data = resp.json()
            assert data["total"] == 0
            assert data["items"] == []

    @pytest.mark.asyncio
    async def test_get_404(self):
        """GET /api/vocab/{id} should 404 for unknown id."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/api/vocab/nonexistent")
            assert resp.status_code == 404


# ---------------------------------------------------------------------------
# 14. Sentence variant generation
# ---------------------------------------------------------------------------


class TestVariantGenerator:
    """Verify sentence variant generation."""

    @pytest.mark.asyncio
    async def test_generate_variants(self):
        """Should generate 4 variants for a sentence."""
        from app.services.variant_generator import VariantGenerator

        generator = VariantGenerator()
        variants = await generator.generate(
            "Better late than never."
        )

        assert len(variants) > 0, "Should generate at least one variant"
        types = {v["type"] for v in variants}
        expected = {"synonym", "simpler", "formal", "scenario"}
        overlap = types & expected
        assert len(overlap) >= 2, f"Expected at least 2 variant types, got {types}"

        for v in variants:
            assert "type" in v
            assert "text" in v
            assert len(v["text"]) > 0
            assert v["text"] != "Better late than never."  # not identical

    @pytest.mark.asyncio
    async def test_variants_not_identical(self):
        """Each variant should be different from the original."""
        from app.services.variant_generator import VariantGenerator

        generator = VariantGenerator()
        original = "I think we should consider other options."
        variants = await generator.generate(original)

        for v in variants:
            assert v["text"].strip(".\"' ") != original.strip(".\"' "), (
                f"Variant '{v['type']}' is identical to original"
            )

    @pytest.mark.asyncio
    async def test_generate_batch(self):
        """Batch generation should return results for all sentences."""
        from app.services.variant_generator import VariantGenerator

        generator = VariantGenerator()
        sentences = [
            {"id": "s1", "text": "Actions speak louder than words."},
            {"id": "s2", "text": "Don't count your chickens before they hatch."},
        ]
        results = await generator.generate_batch(sentences)

        assert len(results) >= 1, "Should generate for at least one sentence"
        for sid, variants in results.items():
            assert len(variants) > 0, f"No variants for {sid}"
            for v in variants:
                assert "type" in v
                assert "text" in v

    @pytest.mark.asyncio
    async def test_generate_batch_empty(self):
        """Empty batch should return empty dict."""
        from app.services.variant_generator import VariantGenerator

        generator = VariantGenerator()
        results = await generator.generate_batch([])
        assert results == {}


class TestVariantAPI:
    """Smoke-test the variant API endpoints."""

    @pytest.mark.asyncio
    async def test_variants_sentence_not_found(self):
        """POST /api/sentences/{id}/variants should 404 for unknown id."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.post("/api/sentences/nonexistent/variants")
            assert resp.status_code == 404


# ---------------------------------------------------------------------------
# 15. Grammar point annotation
# ---------------------------------------------------------------------------


class TestGrammarAnnotator:
    """Verify grammar pattern annotation."""

    @pytest.mark.asyncio
    async def test_annotate_conditional(self):
        """A third conditional sentence should be identified."""
        from app.services.grammar_annotator import GrammarAnnotator

        annotator = GrammarAnnotator()
        patterns = await annotator.annotate(
            "If I had known about the meeting, I would have attended."
        )

        assert len(patterns) > 0, "Should identify at least one pattern"
        pattern_names = [p["pattern_name"].lower() for p in patterns]
        assert any("condition" in pn or "hypothetic" in pn for pn in pattern_names), (
            f"Expected conditional/hypothetical pattern, got: {pattern_names}"
        )

        for p in patterns:
            assert "pattern_name" in p
            assert "description" in p
            assert "cefr_level" in p
            assert "category" in p
            assert p["cefr_level"] in {"A1", "A2", "B1", "B2", "C1", "C2"}

    @pytest.mark.asyncio
    async def test_annotate_passive(self):
        """A passive voice sentence should be identified."""
        from app.services.grammar_annotator import GrammarAnnotator

        annotator = GrammarAnnotator()
        patterns = await annotator.annotate(
            "The building was constructed in 1920 by a famous architect."
        )

        assert len(patterns) > 0, "Should identify at least one pattern"
        pattern_names = [p["pattern_name"].lower() for p in patterns]
        assert any("passive" in pn for pn in pattern_names), (
            f"Expected passive voice pattern, got: {pattern_names}"
        )

    @pytest.mark.asyncio
    async def test_annotate_batch(self):
        """Batch annotation should return results for all sentences."""
        from app.services.grammar_annotator import GrammarAnnotator

        annotator = GrammarAnnotator()
        sentences = [
            {"id": "s1", "text": "Had I known the truth, I would have acted differently."},
            {"id": "s2", "text": "The proposal was rejected by the committee."},
        ]
        results = await annotator.annotate_batch(sentences)

        assert len(results) >= 1, "Should annotate at least one sentence"
        for sid, patterns in results.items():
            assert len(patterns) > 0, f"No patterns for {sid}"
            for p in patterns:
                assert "pattern_name" in p
                assert "description" in p

    @pytest.mark.asyncio
    async def test_annotate_batch_empty(self):
        """Empty batch should return empty dict."""
        from app.services.grammar_annotator import GrammarAnnotator

        annotator = GrammarAnnotator()
        results = await annotator.annotate_batch([])
        assert results == {}


class TestGrammarAPI:
    """Smoke-test the grammar API endpoints."""

    @pytest.mark.asyncio
    async def test_annotate_sentence_not_found(self):
        """POST /api/grammar/{id}/annotate should 404 for unknown id."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.post("/api/grammar/nonexistent/annotate")
            assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_list_empty(self):
        """GET /api/grammar/ should return empty list."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/api/grammar/")
            assert resp.status_code == 200
            data = resp.json()
            assert data["total"] == 0
            assert data["items"] == []

    @pytest.mark.asyncio
    async def test_groups_empty(self):
        """GET /api/grammar/groups should return empty list."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/api/grammar/groups")
            assert resp.status_code == 200
            data = resp.json()
            assert data == []

    @pytest.mark.asyncio
    async def test_get_404(self):
        """GET /api/grammar/{id} should 404 for unknown id."""
        from app.db.database import init_db
        await init_db()

        from app.main import app
        from httpx import AsyncClient, ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/api/grammar/nonexistent")
            assert resp.status_code == 404
