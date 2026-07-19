"""
Backend B: Embedding Similarity + LLM Re-ranking.

Uses sentence embeddings for fast recall, then Claude for precision
re-ranking of the top candidates.  This hybrid approach combines the
speed of vector similarity with the nuanced judgment of an LLM.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import numpy as np

from app.backends.base import BackendError, InsufficientDataError, ScoredSentence, ScoringBackend

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt constants
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert language teacher. Your task is to identify sentences "
    "worth learning for an English language learner. A sentence is worth "
    "learning if it contains useful vocabulary, natural phrasing, interesting "
    "grammatical structures, or common idiomatic expressions that a learner "
    "should master."
)

RERANK_TEMPLATE = """Here are some annotated examples of sentences and whether they are worth learning:

{examples}

Now, re-rank the following sentences.  For each sentence, assign a score between
0.0 (definitely not worth learning) and 1.0 (definitely worth learning).
Provide a brief reasoning for each score.

The sentences are already roughly sorted by a similarity-based metric, but you
should use your expert judgment to produce the most accurate ordering.

Sentences to re-rank:

{candidates}

Respond with **only** a JSON object in this exact format:

{{"scores": [{{"index": 1, "score": 0.85, "reasoning": "..."}}, ...]}}

Do not include any other text, markdown, or code fences."""

EXPLANATION_SYSTEM = (
    "You are an expert English language teacher.  Explain concisely why each "
    "sentence below received its score.  Focus on vocabulary, grammar, "
    "idiomatic expressions, and natural phrasing."
)

EXPLANATION_TEMPLATE = """Here are scored sentences.  For each one, write a
short explanation (1-2 sentences) of why it received its score.  Explain what
makes the sentence valuable (or not) for an English learner.

{scored_sentences}

Respond with **only** a JSON object:

{{"explanations": [{{"index": 1, "explanation": "..."}}]}}

Do not include any other text, markdown, or code fences."""

FEATURE_EXPLANATION_TEMPLATE = """Explain why this sentence is or is not worth
learning for an English language learner.  Consider the sentence's features:

Sentence: "{text}"
Score: {score:.2f}
Features: {features}

Write a 1-2 sentence explanation."""


# ---------------------------------------------------------------------------
# EmbeddingRerankBackend
# ---------------------------------------------------------------------------


class EmbeddingRerankBackend(ScoringBackend):
    """Hybrid embedding + LLM re-ranking backend.

    Uses sentence-transformer embeddings for fast initial recall, then
    sends the top candidates to Claude for precision re-ranking.  The
    similarity-based scoring uses centroids of positive and negative
    annotated examples.
    """

    name = "embedding_rerank"
    min_annotations = 15

    def __init__(self, api_key: str | None = None, feature_extractor: "FeatureExtractor | None" = None) -> None:
        from app.services.llm_client import LLMClient
        from app.services.feature_extractor import FeatureExtractor

        self._llm = LLMClient(api_key=api_key)

        if feature_extractor is None:
            self._feature_extractor = FeatureExtractor()
        else:
            self._feature_extractor = feature_extractor

        self._positive_centroid: np.ndarray | None = None
        self._negative_centroid: np.ndarray | None = None
        self._annotation_embeddings: dict[str, list[float]] = {}
        self._is_ready = False
        self._annotations_since_init = 0

        # Stores the full annotation dicts for few-shot prompting during re-rank.
        self._example_pool: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # ScoringBackend interface
    # ------------------------------------------------------------------

    async def initialize(self, annotations: list[dict]) -> None:
        """Compute centroids and populate the vector store from annotations.

        Parameters
        ----------
        annotations : list[dict]
            Each dict must contain at least ``sentence_id``, ``text``,
            ``label`` (bool), and ``annotated_at``.
        """
        if len(annotations) < self.min_annotations:
            raise InsufficientDataError(
                f"EmbeddingRerankBackend needs at least {self.min_annotations} "
                f"annotations but only {len(annotations)} were provided."
            )

        # Extract texts and compute embeddings.
        texts = [a["text"] for a in annotations]
        embeddings = self._feature_extractor.compute_embeddings(texts)

        # Separate into positive and negative sets.
        positive_embs: list[list[float]] = []
        negative_embs: list[list[float]] = []

        for ann, emb in zip(annotations, embeddings):
            sid = ann["sentence_id"]
            self._annotation_embeddings[sid] = emb

            if ann.get("label"):
                positive_embs.append(emb)
            else:
                negative_embs.append(emb)

        # Compute centroids.
        if positive_embs:
            self._positive_centroid = self._compute_centroid_array(positive_embs)
        else:
            raise InsufficientDataError(
                "Cannot initialize: no positive annotations found."
            )

        if negative_embs:
            self._negative_centroid = self._compute_centroid_array(negative_embs)

        # Build ChromaDB vector store with all annotated sentences.
        self._feature_extractor.build_vector_store(
            sentences=texts,
            sentence_ids=[a["sentence_id"] for a in annotations],
            collection_name="sentences",
        )

        # Store annotation pool for few-shot re-ranking.
        self._example_pool = list(annotations)

        self._is_ready = True
        self._annotations_since_init = 0
        logger.info(
            "EmbeddingRerankBackend initialised with %d annotations "
            "(%d positive, %d negative).",
            len(annotations),
            len(positive_embs),
            len(negative_embs),
        )

    async def score(
        self,
        sentences: list[dict],
        n_to_score: int | None = None,
    ) -> list[ScoredSentence]:
        """Score *sentences* using embedding similarity then LLM re-ranking.

        Parameters
        ----------
        sentences : list[dict]
            Each dict has ``id`` and ``text`` keys.
        n_to_score : int | None
            When set, return only the top *n_to_score* sentences.

        Returns
        -------
        list[ScoredSentence]
            Sorted by score descending.
        """
        if not self._is_ready:
            raise BackendError(
                "EmbeddingRerankBackend is not initialized. "
                "Call `initialize()` first."
            )
        if self._positive_centroid is None:
            raise BackendError(
                "EmbeddingRerankBackend has no positive centroid. "
                "Re-initialise with annotations."
            )

        self._annotations_since_init += len(sentences)

        # Phase 1: compute embeddings and similarity scores for all candidates.
        texts = [s["text"] for s in sentences]
        embeddings = self._feature_extractor.compute_embeddings(texts)

        scored: list[tuple[int, dict, float, list[float]]] = []
        for i, (sent, emb) in enumerate(zip(sentences, embeddings)):
            emb_arr = np.asarray(emb, dtype=np.float64)

            sim_pos = self._cosine_sim(emb_arr, self._positive_centroid)

            if self._negative_centroid is not None:
                sim_neg = self._cosine_sim(emb_arr, self._negative_centroid)
            else:
                sim_neg = 0.0

            combined = sim_pos - 0.5 * sim_neg
            combined = max(0.0, min(1.0, combined))

            scored.append((i, sent, combined, emb))

        # Sort by combined score descending.
        scored.sort(key=lambda t: t[2], reverse=True)

        total = len(scored)
        rerank_cutoff = min(50, total)

        # Phase 2: LLM re-rank the top candidates.
        if rerank_cutoff > 0:
            rerank_candidates = scored[:rerank_cutoff]
            llm_scores = await self._llm_rerank(
                candidates=[item[1] for item in rerank_candidates],
            )

            # Build result: LLM scores for top N, similarity scores for the rest.
            result: list[ScoredSentence] = []

            # Merge LLM results into the top candidates.
            llm_by_idx: dict[int, dict[str, Any]] = {}
            for entry in llm_scores:
                llm_by_idx[entry["index"]] = entry

            for rank, (orig_idx, sent, sim_score, _emb) in enumerate(rerank_candidates):
                llm_entry = llm_by_idx.get(rank + 1)  # 1-based index in prompt
                if llm_entry is not None:
                    result.append(
                        ScoredSentence(
                            sentence_id=sent["id"],
                            text=sent["text"],
                            score=float(llm_entry["score"]),
                            explanation=llm_entry.get("reasoning"),
                        )
                    )
                else:
                    # Fallback: LLM didn't return a score for this entry.
                    result.append(
                        ScoredSentence(
                            sentence_id=sent["id"],
                            text=sent["text"],
                            score=sim_score,
                            explanation=None,
                        )
                    )

            # Remaining sentences (beyond top-50) keep similarity scores.
            for orig_idx, sent, sim_score, _emb in scored[rerank_cutoff:]:
                result.append(
                    ScoredSentence(
                        sentence_id=sent["id"],
                        text=sent["text"],
                        score=sim_score,
                        explanation=None,
                    )
                )

            # Sort by score descending (LLM may have re-ordered).
            result.sort(key=lambda s: s.score, reverse=True)
        else:
            result = [
                ScoredSentence(
                    sentence_id=sent["id"],
                    text=sent["text"],
                    score=score,
                    explanation=None,
                )
                for _orig_idx, sent, score, _emb in scored
            ]

        if n_to_score is not None:
            result = result[:n_to_score]

        return result

    def needs_retraining(self) -> bool:
        """Return ``True`` if enough annotations have accumulated to warrant re-training."""
        return self._annotations_since_init >= 20

    async def get_explanations(
        self, scored: list[ScoredSentence]
    ) -> list[ScoredSentence]:
        """Add explanations to scored sentences.

        Sentences already scored by the LLM already have explanations.
        For similarity-scored sentences, generate explanations via
        feature analysis and a lightweight Claude prompt.
        """
        missing = [
            (i, s)
            for i, s in enumerate(scored)
            if not s.explanation
        ]

        if not missing:
            return scored

        # For missing explanations, generate feature-based explanations.
        texts = [s.text for s, _ in [list(item) for item in missing]]  # type: ignore[index]
        # Correct unpacking: missing is list of (idx, ScoredSentence)
        missing_texts = [s.text for _idx, s in missing]

        # Batch prompt for Claude to explain the missing ones.
        lines: list[str] = []
        for idx, s in missing:
            lines.append(f"{idx + 1}. [{s.score:.2f}] {s.text}")

        prompt = EXPLANATION_TEMPLATE.format(
            scored_sentences="\n".join(lines)
        )

        try:
            raw = await self._call_llm(prompt, system=EXPLANATION_SYSTEM)
            exp_map: dict[int, str] = {}
            for entry in raw:
                exp_map[entry["index"]] = entry.get("explanation", "")

            for orig_idx, s in missing:
                s.explanation = exp_map.get(orig_idx + 1, "")
        except BackendError:
            # If Claude fails, generate lightweight explanations from features.
            for orig_idx, s in missing:
                try:
                    features = self._feature_extractor.compute_structural_features(s.text)
                    s.explanation = self._feature_based_explanation(s, features)
                except Exception:
                    # Feature extraction can fail on malformed text or when
                    # spaCy model is unavailable. Fall back to empty explanation.
                    s.explanation = ""

        return scored

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    # ------------------------------------------------------------------
    # Internal helpers — embedding math
    # ------------------------------------------------------------------

    def _compute_centroid(self, embeddings: list[list[float]]) -> list[float]:
        """Compute the element-wise mean of all embeddings.

        Parameters
        ----------
        embeddings : list[list[float]]
            A list of embedding vectors.

        Returns
        -------
        list[float]
            The mean vector.
        """
        return self._feature_extractor.compute_centroid(embeddings)

    @staticmethod
    def _compute_centroid_array(embeddings: list[list[float]]) -> np.ndarray:
        """Compute centroid and return as numpy array for fast dot-product."""
        arr = np.asarray(embeddings, dtype=np.float64)
        return arr.mean(axis=0)

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two numpy arrays."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return float(np.dot(a, b) / (norm_a * norm_b))

    # ------------------------------------------------------------------
    # Internal helpers — LLM re-ranking
    # ------------------------------------------------------------------

    def _select_examples(self, n: int = 20) -> list[dict[str, Any]]:
        """Select diverse examples from the annotation pool for few-shot prompting.

        Strategy
        --------
        * Include both positive and negative examples.
        * Prioritise recent annotations.
        * Cover different sentence patterns.
        """
        if len(self._example_pool) <= n:
            return list(self._example_pool)

        sorted_pool = sorted(
            self._example_pool,
            key=lambda a: a.get("annotated_at", ""),
            reverse=True,
        )

        positives = [a for a in sorted_pool if a.get("label")]
        negatives = [a for a in sorted_pool if not a.get("label")]

        half = max(1, n // 2)
        selected: list[dict[str, Any]] = []

        selected += self._diverse_pick(positives, half)
        selected += self._diverse_pick(negatives, n - len(selected))

        remaining = [a for a in sorted_pool if a not in selected]
        while len(selected) < n and remaining:
            selected.append(remaining.pop(0))

        return selected[:n]

    @staticmethod
    def _diverse_pick(
        items: list[dict[str, Any]], limit: int
    ) -> list[dict[str, Any]]:
        """Pick up to *limit* items encouraging pattern diversity."""
        if not items or limit <= 0:
            return []

        buckets: dict[str, list[dict[str, Any]]] = {
            "short": [],
            "long": [],
            "question": [],
            "exclaim": [],
            "other": [],
        }

        for item in items:
            text = item.get("text", "")
            if "?" in text:
                buckets["question"].append(item)
            elif "!" in text:
                buckets["exclaim"].append(item)
            elif len(text) <= 60:
                buckets["short"].append(item)
            elif len(text) > 120:
                buckets["long"].append(item)
            else:
                buckets["other"].append(item)

        picked: list[dict[str, Any]] = []
        per_bucket = max(1, limit // 5)

        for key in ("short", "long", "question", "exclaim", "other"):
            take = min(per_bucket, limit - len(picked))
            for item in buckets[key][:take]:
                if item not in picked:
                    picked.append(item)

        for bucket in buckets.values():
            for item in bucket:
                if len(picked) >= limit:
                    break
                if item not in picked:
                    picked.append(item)

        return picked[:limit]

    def _build_rerank_prompt(
        self,
        examples: list[dict[str, Any]],
        candidates: list[dict],
    ) -> str:
        """Format examples and candidates into the re-rank prompt."""
        example_lines: list[str] = []
        for ex in examples:
            label = "WORTH LEARNING" if ex.get("label") else "NOT WORTH LEARNING"
            text = ex.get("text", "")
            example_lines.append(f'- "{text}" -> {label}')

        candidate_lines: list[str] = []
        for i, cand in enumerate(candidates, start=1):
            candidate_lines.append(f"{i}. {cand['text']}")

        return RERANK_TEMPLATE.format(
            examples="\n".join(example_lines),
            candidates="\n".join(candidate_lines),
        )

    async def _llm_rerank(self, candidates: list[dict]) -> list[dict[str, Any]]:
        """Send top candidates to Claude for re-ranking.

        Parameters
        ----------
        candidates : list[dict]
            Each dict has ``id`` and ``text`` keys.  Maximum 50.

        Returns
        -------
        list[dict]
            Parsed scores list from Claude.
        """
        if not candidates:
            return []

        examples = self._select_examples(n=20)
        prompt = self._build_rerank_prompt(examples, candidates)

        return await self._call_llm(prompt, system=SYSTEM_PROMPT)

    async def _call_llm(
        self,
        prompt: str,
        system: str = SYSTEM_PROMPT,
    ) -> list[dict[str, Any]]:
        """Send a prompt to the LLM and parse the JSON response.

        Retries once with a stricter prompt if parsing fails.
        """
        async def _attempt(strict: bool = False) -> list[dict[str, Any]]:
            user_prompt = prompt
            if strict:
                user_prompt = (
                    f"{prompt}\n\n"
                    "IMPORTANT: Your entire response must be valid JSON and "
                    "nothing else.  Start with {{ and end with }}.  Do NOT "
                    "wrap the JSON in ``` fences."
                )

            resp = await self._llm.chat_json(
                user_message=user_prompt,
                system_message=system,
            )
            return resp.get("scores", [])

        try:
            return await _attempt(strict=False)
        except (json.JSONDecodeError, KeyError, IndexError, ValueError):
            try:
                return await _attempt(strict=True)
            except (json.JSONDecodeError, KeyError, IndexError, ValueError) as exc:
                raise BackendError(
                    f"Failed to parse LLM response after retry: {exc}"
                ) from exc

    @staticmethod
    def _parse_json_response(text: str) -> list[dict[str, Any]]:
        """Extract JSON from *text* and return the ``scores`` list."""
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)

        data = json.loads(cleaned)
        return data.get("scores", [])

    # ------------------------------------------------------------------
    # Internal helpers — feature-based explanations
    # ------------------------------------------------------------------

    @staticmethod
    def _format_features(features: dict[str, Any]) -> str:
        """Create a human-readable summary of structural features."""
        parts: list[str] = []
        parts.append(f"{features.get('sentence_length', 0)} words")
        parts.append(f"avg word length {features.get('avg_word_length', 0):.1f}")
        parts.append(f"reading ease {features.get('flesch_reading_ease', 0):.0f}")
        parts.append(f"grade level {features.get('flesch_kincaid_grade', 0):.1f}")

        if features.get("has_passive_voice"):
            parts.append("contains passive voice")
        if features.get("has_conditional"):
            parts.append("contains conditional")
        if features.get("has_negation"):
            parts.append("contains negation")
        if features.get("has_question"):
            parts.append("is a question")
        if features.get("named_entity_count", 0) > 0:
            parts.append(f"{features['named_entity_count']} named entities")
        if features.get("clause_count", 1) > 1:
            parts.append(f"{features['clause_count']} clauses")

        return "; ".join(parts)

    @staticmethod
    def _feature_based_explanation(
        sentence: ScoredSentence,
        features: dict[str, Any],
    ) -> str:
        """Generate a brief rule-based explanation from features."""
        score = sentence.score

        reasons: list[str] = []

        if features.get("sentence_length", 0) > 20:
            reasons.append("longer sentence with complex structure")
        elif features.get("sentence_length", 0) < 5:
            reasons.append("very short, limited learning value")

        if features.get("has_passive_voice"):
            reasons.append("demonstrates passive voice construction")

        if features.get("has_conditional"):
            reasons.append("demonstrates conditional phrasing")

        if features.get("has_negation"):
            reasons.append("contains negation patterns")

        if features.get("named_entity_count", 0) > 1:
            reasons.append("contains named entities")

        clause_count = features.get("clause_count", 1)
        if clause_count > 2:
            reasons.append("multi-clause sentence")

        reading_ease = features.get("flesch_reading_ease", 50)
        if reading_ease < 30:
            reasons.append("more challenging readability")

        if not reasons:
            if score >= 0.5:
                reasons.append("contains natural phrasing")
            else:
                reasons.append("limited linguistic complexity")

        if score >= 0.7:
            verdict = "Worth learning because it"
        elif score >= 0.4:
            verdict = "Marginally useful; it"
        else:
            verdict = "Less valuable for learning; it"

        return f"{verdict} {reasons[0]}." if reasons else verdict + "."
