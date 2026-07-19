# Project Manual — Evangelion English Exploration

A comprehensive guide to understanding this project: what it does, how it works, key code paths, design decisions, and service topology. Read this after README.md if you want to understand the internals.

---

## 1. What Problem Does This Solve?

**Core scenario**: A user imports English subtitle files (SRT/VTT/ASS) from movies, TV shows, or games. The system scores every sentence by "how worth learning" it is — a combination of linguistic richness, practical usefulness, and the user's personal preferences. The user annotates sentences (worth learning / skip), and the system learns from those annotations to improve future scoring.

**The "worth learning" metric** is not just semantic complexity. It balances:
1. **Vocabulary richness** — uncommon words, idioms, phrasal verbs
2. **Structural complexity** — subordinate clauses, passives, conditionals
3. **Practical utility** — how often you'd actually use this in real life
4. **User preference** — learned from annotations via active learning

---

## 2. Data Flow (End to End)

```
User uploads SRT file
    │
    ▼
SubtitleParser.parse_file()
    ├── 3-stage pipeline: parse → filter noise → merge short lines
    └── Returns ParsedSubtitles (list of sentences with timestamps)
    │
    ▼
Sentence records persisted to SQLite
    │
    ▼
FeatureExtractor.compute_embeddings() + compute_structural_features()
    ├── sentence-transformers: 768-dim embeddings (all-MiniLM-L6-v2)
    └── spaCy: token-level features (depth, clauses, POS diversity, etc.)
    │
    ▼
Scoring Backend (A/B/C/D)
    ├── Backend A: LLM prompt with few-shot examples
    ├── Backend B: positive/negative centroid cosine similarity
    ├── Backend C: SetFit few-shot classifier
    └── Backend D: LoRA fine-tuned LLM
    │
    ▼
Scored sentences displayed in frontend
    │
    ▼
User annotates (Worth Learning / Skip / Not Sure)
    │
    ▼
Annotation records saved → backends re-initialize when threshold met
    │
    ▼
Active learning loop: backends improve with more annotations
```

---

## 3. Key Code Paths

### 3.1 Scoring Pipeline Entry Point

`app/api/pipeline_routes.py` → `POST /api/pipelines/{name}/run`

```
PipelineRunner.run()
  ├── Stage 1: Recall — fetch unannotated sentences from DB
  ├── Stage 2: Rank — backend.score() returns top-N
  └── Stage 3: Explain — optional LLM explanation per sentence
```

### 3.2 Backend A: Few-Shot LLM (`app/backends/fewshot_llm.py`)

The most important backend for understanding the scoring logic.

1. **Prompt construction**: Builds a system prompt with CEFR descriptors + scoring criteria
2. **Few-shot selection**: Picks diverse annotated examples using `_select_diverse_examples()`
3. **LLM call**: Sends prompt via `LLMClient.chat_json()` with `json_mode=True`
4. **Score extraction**: Parses `{"scores": [{"id": "...", "score": 0.0-1.0, "explanation": "..."}]}`

The diversity sampling in `_select_diverse_examples()` ensures the few-shot examples cover different score ranges and sentence types, not just the most recent annotations.

### 3.3 Backend B: Embedding + Rerank (`app/backends/embedding_rerank.py`)

Two-phase cascade:

1. **Phase 1 — Recall**: Compute sentence embeddings, query ChromaDB for top-200 similar
2. **Phase 2 — Rerank**: Score each candidate against both positive and negative centroids

```
score = cosine_similarity(candidate, positive_centroid)
      - cosine_similarity(candidate, negative_centroid)
```

Subtracting the negative similarity penalizes sentences that are semantically similar to "skip" examples.

### 3.4 Feature Extraction (`app/services/feature_extractor.py`)

`FeatureExtractor.compute_structural_features()` extracts 12 features per sentence:

| Feature | What it measures |
|---------|-----------------|
| `sentence_length` | Word count (excluding punctuation) |
| `avg_word_length` | Average characters per word |
| `dependency_depth` | Max depth of spaCy dependency parse tree |
| `clause_count` | Approximate clauses (subordinating conjunctions + relative pronouns) |
| `pos_diversity` | Unique POS tags / total tokens |
| `named_entity_count` | Named entities detected |
| `has_passive_voice` | Passive construction detected |
| `has_conditional` | "if"/"whether"/"unless" present |
| `has_question` | Ends with "?" |
| `has_negation` | Negation dependency detected |
| `flesch_reading_ease` | Readability score |
| `flesch_kincaid_grade` | Grade level estimate |

### 3.5 LLM Client (`app/services/llm_client.py`)

Unified OpenAI-compatible client. Key design:

- **Lazy initialization**: `AsyncOpenAI` client created on first use
- **Dual sync/async**: `chat()` and `chat_sync()` for both contexts
- **JSON extraction**: `chat_json()` tries `json_mode` first, falls back to regex extraction
- **Provider presets**: `PROVIDER_PRESETS` dictionary maps provider names to base URLs + models

### 3.6 Request Lifecycle (Example)

```
GET /api/annotations/active-learning/start
  │
  ├── annotation_routes.py: active_learning_start()
  │     ├── get_backend("fewshot_llm")  → FewShotLLMBackend instance
  │     ├── _select_unannotated_sentences(session, source_id, pool_size)
  │     │     └── SELECT ... FROM sentences WHERE id NOT IN
  │     │         (SELECT sentence_id FROM annotations)
  │     ├── backend.initialize(existing_annotations)  ← if not ready
  │     │     └── Builds prompt templates, selects few-shot examples
  │     └── backend.score(candidates, n_to_score=batch_size)
  │           └── LLMClient.chat_json(prompt)
  │                 └── AsyncOpenAI.chat.completions.create()
  │                       └── HTTP POST to DeepSeek/GLM/OpenAI API
  │
  └── Response: {batch_id, backend_name, candidates: [{sentence_id, text, score, explanation}]}
```

---

## 4. Data Model

```
SourceFile (1) ──── (N) Sentence (1) ──── (N) Annotation
                         │ (1)
                         ├─── (1) ContextSummary
                         ├─── (1) ExtractedAudio
                         ├─── (N) Translation
                         ├─── (N) VocabularyItem
                         ├─── (N) GrammarPoint
                         └─── (1) LearningRecord
```

### Key Design Decisions

- **Annotation is separate from Sentence**: Annotations have their own lifecycle (batch_id, backend_used, annotated_at). Same sentence can have multiple annotations across different batches for comparison.
- **ContextSummary is 1:1**: Each sentence has at most one summary. If regenerated, the old one is replaced.
- **Translation is 1:N**: One sentence can be translated into multiple languages.
- **VocabularyItem and GrammarPoint reference sentences**: Both are extracted via LLM and can be regenerated. Previous results are deleted before re-extraction.
- **cefr_level appears on Sentence, VocabularyItem, and GrammarPoint**: Different granularities — a sentence might be B1 overall, but contain a C1-level vocabulary word.

---

## 5. Scoring Backend Design

### Why Four Backends?

| Backend | Strengths | Weaknesses |
|---------|-----------|------------|
| **A: Few-Shot LLM** | Best quality, requires few annotations | Expensive per call, slower |
| **B: Embedding+Rerank** | Fast, zero API cost after setup | Needs annotated examples for centroids |
| **C: SetFit** | Very fast inference, good with 100+ annotations | Training required, less nuanced |
| **D: LoRA Fine-tune** | Most personalized, captures subtle preferences | GPU required, 100+ annotations |

The pipeline matrix compares them:
```
Pipeline "embed+claude"  → Recall: B, Rank: A  (best quality, moderate cost)
Pipeline "embed+embed"   → Recall: B, Rank: B  (fastest, zero API cost)
Pipeline "llm+llm"       → Recall: A, Rank: A  (best quality, highest cost)
```

### Active Learning Loop

1. User requests a batch of unannotated sentences
2. Backend scores candidates
3. User annotates (worth learning / skip)
4. After `min_annotations` threshold: backend re-initializes with all annotations
5. Next batch benefits from improved scoring

Backend readiness is tracked per-backend:
- `is_ready`: Has minimum annotation count been met?
- `needs_retraining()`: Have new annotations been added since last init?

---

## 6. Service Topology

### Local Mode (Single Machine)

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Frontend   │────▶│  FastAPI    │────▶│   SQLite    │
│  :5173      │     │  :8000      │     │  (file)     │
└─────────────┘     └──────┬──────┘     └─────────────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
       ┌──────────┐ ┌──────────┐ ┌──────────┐
       │ ChromaDB │ │  Redis   │ │  LLM API │
       │(embedded)│ │  :6379   │ │ (external)│
       └──────────┘ └────┬─────┘ └──────────┘
                         │
                    ┌────▼─────┐
                    │   arq    │
                    │  Worker  │
                    │(audio/GPU)│
                    └──────────┘
```

### Cloud Mode (Distributed)

```
┌──────────┐     ┌──────────┐     ┌──────────┐
│ Frontend │────▶│  FastAPI │────▶│  SQLite  │
│ (CDN)    │     │ (Cloud Run)   │ or Cloud │
└──────────┘     └────┬─────┘     │  SQL     │
                      │           └──────────┘
         ┌────────────┼────────────────┐
         ▼            ▼                ▼
   ┌──────────┐ ┌──────────┐    ┌──────────┐
   │ChromaDB  │ │  Redis   │    │   LLM    │
   │(dedicated│ │(Elasti-  │    │  Gateway │
   │ server)  │ │ Cache)   │    │  :8100   │
   └──────────┘ └────┬─────┘    └──────────┘
                     │
         ┌───────────┼───────────┐
         ▼                       ▼
   ┌──────────┐           ┌──────────┐
   │  Audio   │           │   GPU    │
   │  Worker  │           │ Trainer  │
   │  (arq)   │           │  :8200   │
   └──────────┘           │(CUDA)    │
                          └──────────┘
```

### Service Separation

All 4 worker types are independently deployable:

| Worker | Process | Queue | Config |
|--------|---------|-------|--------|
| **Audio** | `arq app.services.audio_worker.WorkerSettings` | Redis | `AUDIO_WORKER_MODE=arq` |
| **GPU Training** | `arq app.services.training_worker.WorkerSettings` | Redis | `GPU_TRAINER_MODE=remote` |
| **LLM Gateway** | `uvicorn app.gateway.main:app --port 8100` | N/A (HTTP) | `LLM_GATEWAY_ENABLED=true` |
| **Web Server** | `uvicorn app.main:app --port 8000` | N/A | `DEPLOY_MODE=cloud` |

---

## 7. Key Design Decisions

### Why SQLite instead of PostgreSQL?

- Zero setup for local development
- Single-file database, easy to backup/copy
- async support via aiosqlite
- Sufficient for single-user English learning tool (not multi-tenant SaaS)
- Can swap to PostgreSQL by changing `DATABASE_URL`

### Why ChromaDB instead of pgvector or FAISS?

- pgvector requires PostgreSQL (see above)
- FAISS is in-memory only, no persistence
- ChromaDB supports both embedded (PersistentClient) and server (HttpClient) modes
- Built-in metadata filtering alongside vector search

### Why in-memory rate limiting in LLM Gateway?

- Single-process gateway for single-user tool
- Sliding window is simpler than Redis-backed rate limiter
- Sufficient for 60 req/min per process
- Upgrade path: swap to Redis-based counter if scaling to multi-process

### Why Stanza was NOT used (spaCy instead)?

- spaCy is faster for token-level processing (POS tags, dependency parsing)
- Stanza is better for linguistic research but overkill for feature extraction
- `en_core_web_md` provides word vectors + parsing in one model

### Why Python 3.14 + ffmpeg-python instead of pydub?

- Python 3.14 removed `audioop` module, breaking pydub
- pydub2 exists but adds another dependency
- ffmpeg-python was already in use for extraction; extending it for stitching/normalization is zero-cost
- ffmpeg is required anyway — no new system dependency

---

## 8. New Learning Features (F1–F5)

### F1: CEFR Difficulty Grading

`POST /api/sentences/{id}/grade` → classifies sentence as A1–C2 via LLM

- Stored as `cefr_level` on the Sentence model
- Batch endpoint processes up to 50 sentences per LLM call
- Color-coded badge on SentenceCard (green=beginner, blue=intermediate, purple=advanced)

### F2: SM-2 Spaced Repetition

`POST /api/progress/record` → records a review with quality (0–5)

- Implements standard SuperMemo SM-2 algorithm
- Tracks `repetitions`, `ease_factor`, `interval_days`, `next_review`
- `GET /api/progress/due` → items due for review (next_review <= now)
- Status flow: new → learning → reviewing → mastered (interval ≥ 90 days)

### F3: Vocabulary Extraction

`POST /api/vocab/extract` → extracts vocabulary via LLM with Chinese definitions

- `VocabularyItem` model: word, lemma, POS, definition, CEFR, is_phrase
- Batch endpoint for efficiency
- Deletes and replaces on re-extraction

### F4: Sentence Variant Generation

`POST /api/sentences/{id}/variants` → generates 4 variants:
- **synonym**: Same meaning, different words
- **simpler**: Easier CEFR level
- **formal**: Academic/professional register
- **scenario**: Same grammar pattern, different context

### F5: Grammar Point Annotation

`POST /api/grammar/{id}/annotate` → identifies grammar patterns via LLM

- `GrammarPoint` model: pattern_name, description, example, CEFR, category
- `GET /api/grammar/groups` → aggregated grammar reference page
- Categories: tense, clause, voice, mood, conditional, modal, etc.

---

## 9. Configuration Reference

All settings via `app/config.py` (Pydantic BaseSettings, loaded from `.env`):

```python
# LLM
LLM_BASE_URL       # API endpoint
LLM_API_KEY        # API key
LLM_MODEL          # Model name
LLM_PROVIDER       # Provider preset: deepseek, qwen, glm, openai, etc.

# Deployment
DEPLOY_MODE        # "local" or "cloud"

# ChromaDB
CHROMA_MODE        # "embedded" or "server"
CHROMA_HOST        # Server host (when CHROMA_MODE=server)
CHROMA_PORT        # Server port (default 8001)

# Workers
AUDIO_WORKER_MODE  # "inline" or "arq"
GPU_TRAINER_MODE   # "local" or "remote"

# Gateway
LLM_GATEWAY_URL    # Gateway URL (when enabled)
LLM_GATEWAY_ENABLED # true/false

# Backend defaults
DEFAULT_BACKEND    # "fewshot_llm"
EMBEDDING_MODEL    # "all-mpnet-base-v2"
LORA_BASE_MODEL    # Base model for LoRA fine-tuning
```

---

## 10. Docker Profiles

| Profile | Services |
|---------|----------|
| (default) | backend, worker, redis, frontend |
| `gpu` | + trainer |
| `chroma` | + chromadb |
| `gateway` | + llm-gateway |
| `full` | all of the above |
