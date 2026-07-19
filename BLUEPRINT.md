# Blueprint — Evangelion English Exploration

**Audience**: Design partner who has read AUDIT.md  
**Purpose**: Map intent, structure, and extension seams for co-designing future work  
**Date**: 2026-07-18 (last revision)
**Not**: A repeat of audit findings, bug list, or test coverage  

---

## 1. Product Walkthrough

### 1.1 Upload Page (`/upload`)

**Components**: File upload form, metadata fields, source file list, parse stats.

**User actions**:
- Drag-and-drop or select `.srt`, `.vtt`, `.ass`, `.ssa` files
- Set metadata: media type (movie/tv_show/game/lyrics/podcast), title, language, episode/season number
- Submit → `POST /api/upload/` (multipart form)
- See parsed result: sentence count, filtered count, merged count
- View imported source files in a table below
- Delete a source file → `DELETE /api/upload/{id}`

**What the user sees after upload**: A table of imported files with columns: filename, title, media type, language, sentence count, upload date. Each row links to `/annotate/{source_id}`.

**API endpoints consumed**: `uploadApi.list()`, `uploadApi.upload()`, `uploadApi.get()`, `uploadApi.delete()`

### 1.2 Annotate Page (`/annotate/:sourceId`)

This is the core interaction surface.

**Initial state**: A "Start" button. User clicks it → `POST /api/annotations/active-learning/start` with `{source_id, backend_name, batch_size}`.

**Active learning state**: The page shows a stream of sentence cards, one at a time. Each card contains:

| Element | Description |
|---------|-------------|
| **Sentence text** | Large, centered, readable. The full sentence from the subtitle file. |
| **Score badge** | (if scored) Colored chip: green (>70%), yellow (40-70%), red (<40%) |
| **CEFR badge** | (if graded) Green for A1/A2, blue for B1/B2, purple for C1/C2 |
| **Explanation** | (if generated) Italic text below the sentence explaining why it scored as it did |
| **Source label** | Small text showing the source filename |

**Annotation actions** (three buttons below the card):
- **Worth Learning** (green, thumbs-up) — label = True
- **Skip This** (red, thumbs-down) — label = False
- **Not Sure** (gray, skip) — skip this sentence, move to next

**Keyboard shortcuts** (intended but not yet implemented in the frontend):
- `1` → Worth Learning (vocabulary)
- `2` → Worth Learning (idiom)
- `3` → Worth Learning (pattern)
- `4` → Worth Learning (cultural)
- `5` → Worth Learning (other)
- `Space` → Not Sure / skip

**After each annotation**: The result is queued locally. When the batch is complete or the user navigates away, `POST /api/annotations/` submits all results.

**Batch complete**: A summary screen shows: total annotated, positive count, negative count, precision (positive/total), and a link to start a new batch.

**API endpoints consumed**: `annotationApi.startActiveLearning()`, `annotationApi.submit()`, `annotationApi.stats()`

### 1.3 Dashboard Page (`/`)

**Components**: Stats cards, source file list, quick-action buttons.

**Stats cards**:
- **Total annotated** — number of annotations in the database
- **Positive / Negative** — split of annotations
- **Backends ready** — how many of the 4 backends are `is_ready`
- **Source files** — total imported files

**Source file table**: Same as upload page, but with an "Annotate" button per row.

**Quick actions**:
- "Start New Annotation Batch" → navigates to `/annotate`
- "Compare Backends" → navigates to `/compare`
- "Export Flashcards" → navigates to `/export`

**API endpoints consumed**: `annotationApi.stats()`, `backendApi.list()`, `uploadApi.list()`

### 1.4 Compare Page (`/compare`)

**Components**: Backend selector (multi-select checkboxes), source file selector, "Run Comparison" button, comparison results table.

**User actions**:
- Select 2-4 backends to compare
- Select a source file (or leave blank for all)
- Click "Run Comparison" → `POST /api/annotations/active-learning/compare`
- Results table: rows = sentences, columns = backend scores + user label

**Each row**: Sentence text, then a column per backend with the score (0.0-1.0) and explanation. If the user has annotated this sentence, a "user label" column shows the human judgment.

**API endpoints consumed**: `annotationApi.compare()`, `backendApi.list()`, `uploadApi.list()`

### 1.5 Pipeline Page (`/pipelines`)

**Components**: Pipeline configurator, pipeline list, run button, matrix results.

**Pipeline configurator**:
- Recall stage dropdown: `None`, `Embedding`
- Rank stage dropdown: `Claude Few-Shot`
- Explain stage dropdown: `None`, `Claude`
- Recall K slider: 50-500
- Pipeline name: auto-generated or custom

**Pipeline list**: Table of registered pipelines with name, recall/rank/explain backends, delete button.

**Matrix run**: "Run Matrix" button → `POST /api/pipelines/matrix` — scores all sentences with all 6 pipelines, returns a comparison table with metrics: Precision@5/10/20, NDCG, latency, cost.

**Matrix results**: A heatmap and a sortable table. Each row is a pipeline. Columns are metrics. Best values are highlighted.

**API endpoints consumed**: `pipelineApi.list()`, `pipelineApi.create()`, `pipelineApi.delete()`, `pipelineApi.matrix()`, `pipelineApi.run()`

### 1.6 Media Page (`/media`)

**Three tabs**: Audio Extraction, Screenshots, Cross-Language (TTS + translation).

**Audio Extraction tab**:
- Select source file
- Select sentences (checkboxes, select all)
- "Extract Audio" → `POST /api/audio/extract`
- Shows extracted clips with play buttons
- "Stitch" → `POST /api/audio/stitch` — concatenates clips with silence gaps

**Screenshots tab**:
- Select source file, specify video path
- Select sentences
- "Extract Screenshots" → `POST /api/media/screenshots`
- Thumbnail grid of extracted frames

**Cross-Language tab**:
- Select source file, select sentences
- Select target languages (checkboxes: French, Spanish, German, Japanese, Chinese)
- "Translate & Speak" → `POST /api/audio/translate-and-speak`
- Shows original + translations with audio playback

**API endpoints consumed**: `audioApi.extract()`, `audioApi.stitch()`, `audioApi.translateAndSpeak()`, `screenshotApi.extract()`, `screenshotApi.list()`, `contextSummaryApi.summarize()`

### 1.7 Export Page (`/export`)

**Components**: Format selector, language selector, sentence filter, preview, download.

**User actions**:
- Select export format: CSV, JSON, Anki (APKG)
- (Optional) Select target languages for translation columns
- (Optional) Filter by source file or minimum score
- "Preview" → `POST /api/export/preview/`
- "Export" → `POST /api/export/`
- Download from generated URL

**API endpoints consumed**: `exportApi.export()`, `exportApi.preview()`, `exportApi.history()`, `exportApi.getDownloadUrl()`

### 1.8 Evaluation Page (`/evaluation`)

**Components**: "Run Evaluation" button, F1 score bar, metrics history table.

**User actions**:
- Click "Run Evaluation" → `GET /api/evaluation/run?backend_name=fewshot_llm`
- Sees results: accuracy, precision, recall, F1 displayed as percentages
- Metrics history table shows all past evaluation runs with version numbers

**What happens**: The evaluation service seeds the database with synthetic annotations if empty, performs a stratified 80/20 train/test split, initializes Backend A with 80% training data, scores the held-out 20%, and persists metrics to `criteria_versions`.

### 1.9 Annotation Enhancements

**Blind mode** (default ON, toggle in page header):
- Score badge, CEFR badge, and explanation are hidden until the user submits their label
- After submission: all hidden elements are revealed with an agree/disagree indicator
- Toggle persists in localStorage

**Context sentences**:
- 2 sentences before and 2 after the current sentence are fetched by index from the same source file
- Displayed above/below the main card in dimmed, smaller text
- No LLM calls needed — fetched via `GET /api/upload/{source_id}/sentences`

**Keyboard shortcuts**:
- `1`-`5` → Worth Learning + category (vocabulary/idiom/pattern/cultural/other)
- `Space` → Not Sure (skip)
- `x` → Skip
- `a`/`d` → legacy positive/negative
- Hint row shown below the card in blind mode

### 1.10 Pre-Filtering at Upload

When a subtitle file is uploaded, the parser now:
1. **Sound-effect removal**: Lines matching `[laughter]`, `[music]`, `(applause)`, etc. are discarded
2. **Exact dedup**: Identical text within the same file is removed (first occurrence kept)
3. **Near-duplicate flagging**: After parsing, sentence embeddings are computed and compared against all existing sentences in the DB. Any with cosine similarity > 0.95 gets `duplicate_of` set to the existing sentence ID and `is_filtered = True`

The upload response reports per-file stats: `total_events`, `filtered_count`, `merged_count`, `sound_effect_count`, `exact_deduped`, `near_deduped`.

### 1.11 Pages Without Frontend Implementation

These have **API endpoints but no frontend page**:

- **CEFR grade trigger** — `POST /api/sentences/{id}/grade` — no UI button to trigger it
- **Vocabulary extraction** — `POST /api/vocab/extract` — no UI
- **Sentence variants** — `POST /api/sentences/{id}/variants` — no UI
- **Grammar annotation** — `POST /api/grammar/{id}/annotate` — no UI
- **Progress tracking** — `POST /api/progress/record` — no UI
- **GPU training** — `POST /api/training/start` — no UI

These are backend-complete features that need frontend work to be usable.

---

## 2. API Surface

### 2.1 Complete Endpoint Inventory

| # | Router File | Method | Path | Consumed By | Notes |
|---|-------------|--------|------|-------------|-------|
| 1 | `upload_routes.py` | `POST` | `/api/upload/` | UploadPage | Multipart form |
| 2 | | `GET` | `/api/upload/` | UploadPage, DashboardPage | |
| 3 | | `GET` | `/api/upload/{id}` | UploadPage | |
| 4 | | `GET` | `/api/upload/{id}/sentences` | AnnotatePage (indirect) | |
| 5 | | `DELETE` | `/api/upload/{id}` | UploadPage | |
| 6 | | `POST` | `/api/upload/youtube` | — | **🚫 Dead API** — no frontend calls it |
| 7 | `annotation_routes.py` | `POST` | `/api/annotations/` | AnnotatePage | Submit annotations |
| 8 | | `GET` | `/api/annotations/` | DashboardPage | History |
| 9 | | `GET` | `/api/annotations/stats` | DashboardPage | |
| 10 | | `POST` | `/api/annotations/active-learning/start` | AnnotatePage | |
| 11 | | `POST` | `/api/annotations/active-learning/submit` | AnnotatePage | |
| 12 | | `GET` | `/api/annotations/active-learning/batch/{id}` | — | **🚫 Dead API** |
| 13 | | `POST` | `/api/annotations/active-learning/compare` | ComparePage | |
| 14 | `audio_routes.py` | `POST` | `/api/audio/extract` | MediaPage | |
| 15 | | `POST` | `/api/audio/stitch` | MediaPage | |
| 16 | | `GET` | `/api/audio/{sentence_id}` | MediaPage | Serve audio file |
| 17 | | `POST` | `/api/audio/translate-and-speak` | MediaPage | |
| 18 | `backend_routes.py` | `GET` | `/api/backends/` | DashboardPage, ComparePage | |
| 19 | | `POST` | `/api/backends/{name}/initialize` | — | **🚫 Dead API** |
| 20 | | `GET` | `/api/backends/{name}/status` | — | **🚫 Dead API** |
| 21 | | `POST` | `/api/backends/{name}/score` | — | **🚫 Dead API** (direct scoring without pipeline) |
| 22 | | `POST` | `/api/backends/compare` | — | **🚫 Dead API** |
| 23 | `export_routes.py` | `POST` | `/api/export/` | ExportPage | |
| 24 | | `GET` | `/api/export/download/{filename}` | ExportPage | File download |
| 25 | | `GET` | `/api/export/history` | ExportPage | |
| 26 | | `GET` | `/api/export/preview/` | ExportPage | |
| 27 | `media_routes.py` | `POST` | `/api/media/screenshots` | MediaPage | |
| 28 | | `GET` | `/api/media/screenshots` | MediaPage | |
| 29 | | `GET` | `/api/media/screenshots/{id}` | MediaPage | Serve image |
| 30 | | `POST` | `/api/media/summarize` | — | **🚫 Dead API** (no frontend context summary UI) |
| 31 | | `GET` | `/api/media/summarize/{sentence_id}` | — | **🚫 Dead API** |
| 32 | `pipeline_routes.py` | `GET` | `/api/pipelines/` | PipelinePage | |
| 33 | | `POST` | `/api/pipelines/` | PipelinePage | |
| 34 | | `DELETE` | `/api/pipelines/{name}` | PipelinePage | |
| 35 | | `POST` | `/api/pipelines/{name}/run` | PipelinePage | |
| 36 | | `POST` | `/api/pipelines/compare` | PipelinePage | |
| 37 | | `POST` | `/api/pipelines/matrix` | PipelinePage | |
| 38 | `sentence_routes.py` | `POST` | `/api/sentences/{id}/grade` | — | **🚫 Dead API** (no frontend) |
| 39 | | `POST` | `/api/sentences/batch-grade` | — | **🚫 Dead API** |
| 40 | | `GET` | `/api/sentences/{id}` | — | **🚫 Dead API** |
| 41 | `progress_routes.py` | `POST` | `/api/progress/record` | — | **🚫 Dead API** |
| 42 | | `GET` | `/api/progress/stats` | — | **🚫 Dead API** |
| 43 | | `GET` | `/api/progress/due` | — | **🚫 Dead API** |
| 44 | | `POST` | `/api/progress/start` | — | **🚫 Dead API** |
| 45 | | `GET` | `/api/progress/{sentence_id}` | — | **🚫 Dead API** |
| 46 | `vocab_routes.py` | `POST` | `/api/vocab/extract` | — | **🚫 Dead API** |
| 47 | | `POST` | `/api/vocab/batch-extract` | — | **🚫 Dead API** |
| 48 | | `GET` | `/api/vocab/` | — | **🚫 Dead API** |
| 49 | | `GET` | `/api/vocab/{id}` | — | **🚫 Dead API** |
| 50 | | `DELETE` | `/api/vocab/{sentence_id}` | — | **🚫 Dead API** |
| 51 | `variant_routes.py` | `POST` | `/api/sentences/{id}/variants` | — | **🚫 Dead API** |
| 52 | | `POST` | `/api/sentences/batch-variants` | — | **🚫 Dead API** |
| 53 | `grammar_routes.py` | `POST` | `/api/grammar/{id}/annotate` | — | **🚫 Dead API** |
| 54 | | `POST` | `/api/grammar/batch-annotate` | — | **🚫 Dead API** |
| 55 | | `GET` | `/api/grammar/` | — | **🚫 Dead API** |
| 56 | | `GET` | `/api/grammar/groups` | — | **🚫 Dead API** |
| 57 | | `GET` | `/api/grammar/{id}` | — | **🚫 Dead API** |
| 58 | | `DELETE` | `/api/grammar/{sentence_id}` | — | **🚫 Dead API** |
| 59 | `training_routes.py` | `POST` | `/api/training/start` | — | **🚫 Dead API** |
| 60 | | `GET` | `/api/training/status/{job_id}` | — | **🚫 Dead API** |
| 61 | | `GET` | `/api/training/jobs` | — | **🚫 Dead API** |

**Dead API surface**: **31 of 61 endpoints** have no frontend consumer. These are backend-complete features (CEFR, progress, vocab, variants, grammar, training) plus a few orphaned endpoints (youtube, backend initialize/status/score, context summary).

### 2.2 Frontend API Client Coverage

The `frontend/src/api/client.ts` file exposes API client objects for:

| Client Object | Endpoints | Has Frontend Page? |
|---------------|-----------|--------------------|
| `uploadApi` | 5 | ✅ UploadPage |
| `annotationApi` | 6 | ✅ AnnotatePage, ComparePage |
| `audioApi` | 4 | ✅ MediaPage |
| `backendApi` | 5 | ✅ DashboardPage, ComparePage |
| `exportApi` | 3 | ✅ ExportPage |
| `pipelineApi` | 6 | ✅ PipelinePage |
| `screenshotApi` | 3 | ✅ MediaPage |
| `contextSummaryApi` | 2 | ❌ No page calls it |
| `sentenceApi` | 3 | ❌ No page calls it |
| `progressApi` | 5 | ❌ No page calls it |
| `vocabApi` | 5 | ❌ No page calls it |
| `grammarApi` | 6 | ❌ No page calls it |

---

## 3. Domain Model Rationale

### 3.1 All 12 Tables

| # | Table | Purpose | Key Fields | Lifecycle | Why Shaped This Way |
|---|-------|---------|------------|-----------|---------------------|
| 1 | `source_files` | One row per uploaded subtitle file | `filename`, `media_type`, `title`, `language`, `episode_number`, `season_number` | Created on upload, deleted by user, cascading delete to sentences | Separated from Sentence so metadata (title, season) is stored once, not repeated per row |
| 2 | `sentences` | One row per subtitle line | `text`, `clean_text`, `start_ms`, `end_ms`, `index`, `source_file_id`, `cefr_level` | Created on upload parse, deleted with source file | Flat table for fast SQL queries. `cefr_level` is nullable because most sentences aren't graded until the user requests it |
| 3 | `translations` | Translated text per sentence per language | `sentence_id`, `language`, `translated_text`, `translator_model`, `tts_audio_path` | Created on demand via translate-and-speak, deleted with sentence | 1:N because one sentence can be translated into many languages. TTS audio path is stored here, not in a separate table |
| 4 | `extracted_audio` | One audio clip per sentence | `sentence_id`, `audio_path`, `source_path` | Created on extract, 1:1 with sentence | 1:1 because each sentence has at most one audio clip. `source_path` references the original media file for re-extraction |
| 5 | `context_summaries` | Scene context for a sentence | `sentence_id`, `summary`, `context_before`, `context_after`, `generated_by` | Created on demand, 1:1 with sentence, replaced on regeneration | Separated from Sentence because context is optional, expensive to generate, and may be regenerated with different parameters |
| 6 | `annotations` | User label on a sentence | `sentence_id`, `label`, `reason_category`, `backend_used`, `backend_score`, `batch_id`, `notes` | Created during active learning, the primary data source for all backends | Separate table because one sentence can have multiple annotations (different batches, different users). `reason_category` was added late (see audit fix #6) |
| 7 | `criteria_versions` | Versioned scoring criteria snapshots | `version_number`, `backend_name`, `criteria_json`, `precision_at_10`, `annotation_count`, `is_active` | **Never populated** — designed but never activated | Designed to track which criteria version was used for each scoring batch, enabling A/B comparison of criteria changes. Would be populated when `create_criteria_version()` is called after backend initialization. |
| 8 | `backend_comparisons` | Cross-backend score comparison | `sentence_id`, `batch_id`, `backend_a_score`, `backend_b_score`, `backend_c_score`, `user_label` | Created during `POST /compare`, updated during annotation submission | Denormalized: one row per sentence per comparison batch, with fixed columns for each backend. This makes the comparison view (sentence + all scores in one row) a simple SELECT. The fixed-column design limits the number of comparable backends to 3 (A/B/C). |
| 9 | `screenshots` | Video frame captures | `sentence_id`, `file_path`, `timestamp_ms`, `frame_type`, `width`, `height` | Created on demand, deleted with sentence | Supports three frame types (start, midpoint, end). Separate from Sentence because screenshots are optional and expensive to generate |
| 10 | `learning_records` | SM-2 spaced repetition state | `sentence_id`, `status`, `repetitions`, `ease_factor`, `interval_days`, `next_review` | Created on first review, updated on each review, deleted with sentence | 1:1 with sentence. SM-2 state is simple enough to be a single row per sentence. Status field (new/learning/reviewing/mastered) is derived from interval length |
| 11 | `vocabulary_items` | Words extracted from sentences | `sentence_id`, `word`, `lemma`, `pos`, `definition`, `cefr_level`, `is_phrase` | Created on demand via LLM extraction, replaced on re-extraction | 1:N because one sentence yields multiple vocabulary items. `is_phrase` flag distinguishes single words from multi-word expressions |
| 12 | `grammar_points` | Grammar patterns in sentences | `sentence_id`, `pattern_name`, `description`, `example`, `cefr_level`, `category` | Created on demand via LLM, replaced on re-annotation | 1:N because one sentence may demonstrate multiple grammar patterns. `category` groups patterns for the reference page |

### 3.2 `criteria_versions` — Design Intent

This table was designed to version-control the scoring criteria used by each backend. The idea:

1. When a backend is initialized with N annotations, the current version of the criteria (prompt template, embedding parameters, SetFit weights) is snapshotted into `criteria_versions`.
2. When the backend is re-initialized after N+20 annotations, a new version is created.
3. `precision_at_10` is computed against held-out annotations to measure if the new version is better.
4. The frontend could display a chart: "Version 3 scored 0.82 precision@10 vs Version 2 scored 0.75."

**What would activate it**: A call to `BackendComparison.get_metrics()` or similar, which would compute precision@K for each version and persist it. **Currently, nothing writes to this table.**

### 3.3 `backend_comparisons` — Design Intent

This table stores the raw scores from a comparison run. It's written by `POST /api/annotations/active-learning/compare` and read by the ComparePage. The `user_label` field is updated when the user subsequently annotates that sentence.

**What would activate it**: The `evaluation` feature (see Task #7 in the audit fix list) would read from this table to compute accuracy/precision/recall/F1 per backend. Currently, `user_label` is always `null` because no comparison-then-annotation flow exists.

---

## 4. Scoring Design Intent

### 4.1 Backend A: Few-Shot LLM — Verbatim Prompt Templates

**System prompt** (applied to every scoring call):

```
You are an expert language teacher. Your task is to identify sentences 
worth learning for an English language learner. A sentence is worth 
learning if it contains useful vocabulary, natural phrasing, interesting 
grammatical structures, or common idiomatic expressions that a learner 
should master.
```

**Few-shot prompt template** (built dynamically per request):

```
Here are some annotated examples of sentences and whether they are worth learning:

{examples}

Now, rate the following sentences.  For each sentence, assign a score between
0.0 (definitely not worth learning) and 1.0 (definitely worth learning).
Provide a brief reasoning for each score.

Sentences to rate:

{candidates}

Respond with **only** a JSON object in this exact format:

{"scores": [{"index": 1, "score": 0.85, "reasoning": "..."}, ...]}

Do not include any other text, markdown, or code fences.
```

**Example format** (constructed from annotations):

```
- "We have been denied access to the building, ergo, we are done." -> WORTH LEARNING
- "Hi." -> NOT WORTH LEARNING
```

**Explanation system prompt** (optional second stage):

```
You are an expert English language teacher.  Explain concisely why each 
sentence below received its score.  Focus on vocabulary, grammar, 
idiomatic expressions, and natural phrasing.
```

**Explanation prompt template** (uses scored sentences):

```
Here are scored sentences.  For each one, write a
short explanation (1-2 sentences) of why it received its score.  Explain what
makes the sentence valuable (or not) for an English learner.

{scored_sentences}

Respond with **only** a JSON object:

{"explanations": [{"index": 1, "explanation": "..."}, ...]}

Do not include any other text, markdown, or code fences.
```

### 4.2 Diversity Selection — Worked Example

The `_diverse_pick()` method in `fewshot_llm.py` selects examples by bucketing annotations into 5 categories:

| Bucket | Criteria | Example |
|--------|----------|---------|
| `short` | length ≤ 60 chars | "Hi." |
| `long` | length > 120 chars | "We have been denied access to the building..." |
| `question` | contains "?" | "What do you think you're doing?" |
| `exclaim` | contains "!" | "You're fired!" |
| `other` | everything else | "Better late than never." |

**Worked example** with 50 annotations and n=25:

1. Sort all annotations by `annotated_at` descending (most recent first)
2. Split into positives (25) and negatives (25)
3. From positives: pick 13 diverse examples (ceil(25/2)) — ~3 per bucket
4. From negatives: pick 12 diverse examples — ~2 per bucket
5. If still under 25, fill with remaining annotations in recency order

**Result**: The few-shot prompt contains roughly 50% positive, 50% negative examples, with each bucket represented. This prevents the LLM from seeing only "Hi." type examples (short) and missing the "long" bucket.

### 4.3 Score Flow into UI

1. Backend A returns `ScoredSentence` with `score` (float 0.0-1.0) and `explanation` (optional string)
2. The pipeline returns these to `annotation_routes.py` → response JSON
3. Frontend renders each sentence card with:
   - Score converted to a colored badge: >0.7 = green (Great), 0.4-0.7 = yellow (Good), <0.4 = red (Review)
   - Score bar: `(score * 100).toFixed(0)%` displayed as a percentage
   - Explanation displayed as italic text below the sentence

### 4.4 Category-Level Criteria — Where It Was Anticipated

The annotation model has `reason_category` (added in audit fix #6), but the scoring backends do not consume it. The original design intended:

- Backend A's prompt could include category-specific instructions ("pay extra attention to idiomatic expressions")
- Backend B's centroids could be category-specific (positive-centroid-for-vocabulary, positive-centroid-for-idiom)
- The system prompt could be extended with category weighting

**Currently, none of this is implemented.** The `reason_category` field exists on the annotation but is never read by any backend. The scoring prompt treats all "worth learning" labels identically.

---

## 5. Extension Seams

### 5.1 Evaluation / Holdout Testing

**Where it plugs in**: A new `app/services/evaluation.py` or `app/api/evaluation_routes.py` service.
**Hook**: `BackendComparison` table already stores `user_label` and backend scores. An evaluation endpoint would:
1. Query `backend_comparisons` where `user_label IS NOT NULL`
2. Compute accuracy, precision, recall, F1 per backend
3. Persist to `criteria_versions.precision_at_10`
4. Optionally, a frontend page showing a dashboard of metrics over time

**What exists**: The `BackendComparison` table schema supports it. `criteria_versions` has metric columns. Nothing reads them.
**What would be new**: The evaluation algorithm, the API endpoint, the frontend page, and the integration into the active learning loop.

### 5.2 Deduplication / Pre-filtering

**Where it plugs in**: `app/services/subtitle_parser.py` or a new `prefilter.py` service.
**Hook**: The parser's `parse_file()` returns `ParsedSubtitles` with `filtered_count` and `merged_count` fields. These are populated but not exposed to the frontend in a useful way.

**What exists**: The `SubtitleParser` has a `filter_noise()` method that removes lines with only punctuation, numbers, or very short text. `merge_short_lines()` concatenates consecutive short lines. The `Sentence` model has `clean_text` for the filtered version.
**What would be new**: A pre-filtering step that:
- Removes duplicate sentences (same text, different timestamps)
- Removes lines that are primarily character names (ass format)
- Removes lines that are sound effects ("[laughter]", "[music]")
- Groups consecutive sentences from the same character into a single item

### 5.3 Category Tagging (vocabulary/idiom/pattern/cultural/other)

**Where it plugs in**: `Annotation.reason_category` field already exists.
**Hook**: The annotation submit flow accepts `reason_category` in the request body. The backend scoring could use it.

**What exists**: The field, the API schema, the database column.
**What would be new**:
- Keyboard shortcuts 1-5 in the frontend (see Product Walkthrough 1.2)
- Category-aware scoring in Backend A (prompt modifications)
- Category-aware centroids in Backend B (split by category)
- Statistics views: "most common category for positives" etc.

### 5.4 Multilingual Reuse

**Where it plugs in**: The `Sentence.language` field and `translator.py` service.
**Hook**: The system currently only scores English sentences. The backends, embeddings, and prompts are English-only.

**What exists**: The `TranslatorService` can translate to 23 languages. The `Sentence` model has a `language` field. The `Training` model has `target_lang`.
**What would be new**:
- Non-English sentence parsing (spaCy models for other languages)
- Non-English embeddings (multilingual sentence-transformers)
- Non-English scoring prompts
- Frontend language selector on the upload page
- Grammar annotation for non-English patterns

### 5.5 Audio Online-Fetch

**Where it plugs in**: `app/services/audio_extractor.py` or a new `audio_fetcher.py`.
**Hook**: The `AudioExtractor.extract_clip()` takes a `source_path` (local file). The `ExtractedAudio.source_path` field stores the original media path.

**What exists**: YouTube import via `youtube_importer.py` downloads video and subtitles. The media path is stored.
**What would be new**:
- An audio-fetch service that, given a sentence with a YouTube source, downloads the relevant segment from the video
- Integration with yt-dlp for segment extraction
- A fallback that uses the YouTube API to get audio for a timestamp range
- This would replace the current workflow where the user must manually provide the video file

### 5.6 SM-2 Review Queue Integration

**Where it plugs in**: `app/services/sm2.py` and `app/api/progress_routes.py` exist, but have no frontend.
**Hook**: The `GET /api/progress/due` endpoint returns items due for review. The `POST /api/progress/record` endpoint accepts a review quality.

**What exists**: The SM-2 algorithm, the API endpoints, the database table.
**What would be new**:
- A "Review" tab in the frontend showing due items
- A review card UI similar to the annotate card but with quality buttons (0-5)
- A dashboard widget showing "X items due for review"
- Spaced repetition integrated into the active learning loop (prioritize items due for review in the next batch)

---

## 6. Dependency Map

### 6.1 Core Path (Always Required)

```
app/main.py (FastAPI)
  ├── app/db/database.py (SQLite + SQLAlchemy)
  ├── app/models/* (all 12 tables)
  ├── app/api/* (all 13 route files)
  ├── app/services/llm_client.py (LLM API calls)
  └── app/services/feature_extractor.py (embeddings + NLP)
```

**What breaks if absent**: None of these are optional. The app won't start without them.

### 6.2 Optional: Redis + arq

```
app/services/audio_worker.py
app/services/training_worker.py
app/services/worker.py
app/api/audio_routes.py  (audio_worker_mode=arq branch)
app/api/training_routes.py  (arq enqueue branch)
```

**What breaks if absent**:
- Audio extraction falls back to inline (sync) mode — works, but blocks the event loop
- GPU training jobs stay queued in-memory (`_jobs` dict) — never actually executed
- The arq worker services (audio_worker, training_worker) are conditionally imported and gracefully degrade to inline/in-memory

**Behavior**: `import arq` is wrapped in try/except in all worker files. If Redis is down, the app logs a warning and continues with inline fallbacks.

### 6.3 Optional: ChromaDB Server

```
app/services/feature_extractor.py → _init_chromadb()
  └── chroma_mode=server → chromadb.HttpClient
```

**What breaks if absent**:
- `chroma_mode=embedded` (default) — no server needed, uses PersistentClient with local SQLite file
- `chroma_mode=server` — `HttpClient` connection fails, `_init_chromadb()` returns `None`, vector store features log warnings and are unavailable

**Behavior**: The `FeatureExtractor` catches the connection failure at `_init_chromadb()` and returns `None`. `build_vector_store()` and `query_similar()` check for `None` and return empty results with a warning log.

### 6.4 Optional: LLM Gateway

```
app/gateway/main.py (standalone service)
```

**What breaks if absent**:
- `llm_gateway_enabled=false` (default) — the app calls LLM APIs directly, no gateway needed
- `llm_gateway_enabled=true` — the app sends requests to the gateway URL. If the gateway is down, all LLM-dependent features (scoring, translation, CEFR, vocab, variants, grammar) fail

**Behavior**: The LLM client reads `llm_base_url` from settings. If the gateway is enabled, `llm_base_url` points to the gateway. Otherwise, it points directly to the provider's API. No code changes needed to switch.

### 6.5 Optional: GPU

```
training/train_lora.py (standalone script)
app/backends/lora_llm.py (Backend D)
app/backends/setfit_classifier.py (Backend C)
```

**What breaks if absent**:
- Backend D (LoRA) — `is_ready` returns `False`, `score()` raises `BackendError` with "Model not trained"
- Backend C (SetFit) — `is_ready` returns `False`, `score()` raises `BackendError` with "SetFit is not installed"
- Backend C and D are not in the default pipeline presets (post-fix)
- The GPU training API (`POST /api/training/start`) accepts jobs but never processes them without a GPU worker

**Behavior**: The app works normally with Backends A and B. The pipeline system skips C/D pipelines. No crashes.

### 6.6 Dependency Graph

```
                      ┌─────────────────────────────────┐
                      │         Frontend (React)         │
                      │  /api/** HTTP calls              │
                      └──────────────┬──────────────────┘
                                     │
                      ┌──────────────▼──────────────────┐
                      │     FastAPI Web Server (:8000)    │
                      │                                  │
                      │  Requires:                       │
                      │    SQLite (database)              │
                      │    LLM API (for scoring/LLM)      │
                      │    spaCy (feature extraction)     │
                      │    ffmpeg (audio)                 │
                      └──────┬─────────┬─────────┬───────┘
                             │         │         │
                ┌────────────┘         │         └────────────┐
                ▼                      ▼                      ▼
      ┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
      │  Redis (optional)│   │ChromaDB (optional)│  │ GPU (optional)  │
      │  arq queue       │   │vector store      │  │LoRA/SetFit      │
      │  audio/GPU jobs  │   │server or embedded│  │training         │
      └─────────────────┘   └─────────────────┘   └─────────────────┘
```

---

## 7. Open Questions

These are the 10 design decisions the original builder was least confident about, phrased as questions for the design partner.

### Q1: Scoring Granularity
Should "worth learning" be a single score (0.0–1.0) or a multi-dimensional rating (vocabulary richness, structural complexity, practical utility)? The current design collapses all dimensions into one score. A multi-dimensional rating would give learners more control but complicates the active learning feedback loop.

### Q2: CEFR → Backend Integration
CEFR grading is currently a separate endpoint (`POST /api/sentences/{id}/grade`) that exists independently of the scoring pipeline. Should CEFR level be a *filter* (only show sentences at B2+), a *weight* (boost score for sentences at the user's target level), or a *display* (just show the badge)? The current design only does the last.

### Q3: SM-2 Review Schedule
The SM-2 interval starts at 1 day, then 6 days, then grows by EF. For a learning tool reviewing 50+ sentences per batch, this means items are due for review very quickly. Should the interval be scaled by a constant (e.g., 2× or 3×) for a slower review cadence? Or should the user control the pace?

### Q4: batch_id Design
The `batch_id` field on annotations groups annotations from the same active learning session. It's also used as a foreign key in `BackendComparison`. But the same `batch_id` value is generated independently by two different endpoints (start and compare). Is this a collision risk, or is UUID4 enough? Should `batch_id` be a proper foreign key to a `batches` table?

### Q5: Backend Comparison Table Schema
`BackendComparison` has fixed columns `backend_a_score`, `backend_b_score`, `backend_c_score`. This limits comparisons to 3 backends. Should this be a normalized schema (one row per backend per sentence per batch) with a JSON scores column, or is the fixed-column design acceptable for the 4-backend ceiling?

### Q6: LLM Gateway Relevance
The LLM Gateway (rate limiting, retry, fallback) was designed for a multi-user, production deployment. For a single-user learning tool, is it over-engineering? The gateway adds an HTTP hop and is never used in local mode. Should it be collapsed into the LLM client as a simple retry decorator?

### Q7: ChromaDB vs. Direct Embedding
The current ChromaDB integration stores sentence embeddings and queries by cosine similarity. But the embedding model is loaded in-process anyway. For a single-user app with <10K sentences, is ChromaDB adding value, or would in-memory `numpy` arrays with `scipy.spatial.distance.cdist` be simpler and faster?

### Q8: User Identity
There is no user model. All annotations belong to an implicit single user. The learning progress (SM-2), vocabulary, and grammar features all assume a single user. If the tool were ever used by multiple people, every table would need a `user_id` column. Should user identity be added now, or deferred?

### Q9: Translation Language Scope
The TTS system supports 23 languages, but the frontend only exposes 5 (French, Spanish, German, Japanese, Chinese). The export system supports a different set. Should the language list be a single source of truth in the config, or per-feature? Should the TTS language list be trimmed to match the frontend?

### Q10: reason_category (Post-Hoc Addition)
The `reason_category` field on annotations was added late (audit fix #6). The backends don't use it. The frontend doesn't display it. The keyboard shortcuts for it don't exist. Was this the right schema change, or should category tagging be a separate dimension (a `CategoryVote` table with 1:N per annotation) to allow multiple categories per sentence?