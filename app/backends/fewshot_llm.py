"""
Backend A: Pure LLM Few-Shot Scoring.

Uses any OpenAI-compatible LLM (DeepSeek, Qwen, GLM, etc.) to score
sentences by showing annotated examples as few-shot prompts.  No model
training is needed — just provide annotated examples and the LLM mimics
the user's annotation style.

Configuration (via settings / .env):
    LLM_BASE_URL=https://api.deepseek.com/v1
    LLM_API_KEY=sk-xxx
    LLM_MODEL=deepseek-chat
"""

from __future__ import annotations

import json
import re
from typing import Any

from app.backends.base import BackendError, ScoredSentence, ScoringBackend
from app.services.llm_client import LLMClient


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

RUBRIC_PROMPT_TEMPLATE = (
    "You are an expert language teacher. "
    "The learner's personal scoring rubric, derived from their annotation history, is:\n\n"
    "{rubric}\n\n"
    "Your task is to identify sentences "
    "worth learning for this particular English language learner."
)

FEWSHOT_TEMPLATE = """Here are some annotated examples of sentences and whether they are worth learning:

{examples}

Now, rate the following sentences.  For each sentence, assign a score between
0.0 (definitely not worth learning) and 1.0 (definitely worth learning).
Provide a brief reasoning for each score.

Sentences to rate:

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

{{"explanations": [{{"index": 1, "explanation": "..."}}, ...]}}

Do not include any other text, markdown, or code fences."""


# ---------------------------------------------------------------------------
# FewShotLLMBackend
# ---------------------------------------------------------------------------


class FewShotLLMBackend(ScoringBackend):
    """Provider-agnostic LLM few-shot scoring backend.

    Stores annotated examples and uses them as few-shot prompts to any
    OpenAI-compatible LLM so the model can mimic the user's annotation
    style.  Works with DeepSeek, Qwen, GLM, OpenAI, or any compatible API.
    """

    name = "fewshot_llm"
    min_annotations = 10

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        """Initialise the backend with an LLMClient.

        If *api_key* / *base_url* / *model* are omitted, values are read
        from ``app.config.settings``.
        """
        self._llm = LLMClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        self._example_pool: list[dict[str, Any]] = []
        self._is_ready = False
        self._rubric: str | None = None
        self._criteria_version_id: str | None = None

    @property
    def rubric(self) -> str | None:
        return self._rubric

    @property
    def criteria_version_id(self) -> str | None:
        return self._criteria_version_id

    # ------------------------------------------------------------------
    # ScoringBackend interface
    # ------------------------------------------------------------------

    async def initialize(self, annotations: list[dict], rubric_text: str | None = None, criteria_version_id: str | None = None) -> None:
        """Store all annotations as an example pool for few-shot prompting.

        Args:
            annotations: List of annotation dicts.
            rubric_text: Optional personal rubric to inject into the system prompt.
            criteria_version_id: ID of the criteria version this rubric came from.
        """
        self._example_pool = list(annotations)
        self._is_ready = True
        self._rubric = rubric_text
        self._criteria_version_id = criteria_version_id

    async def score(
        self,
        sentences: list[dict],
        n_to_score: int | None = None,
    ) -> list[ScoredSentence]:
        """Score *sentences* using few-shot prompting."""
        if not self._is_ready:
            raise BackendError(
                "FewShotLLMBackend is not initialized. Call `initialize()` first."
            )
        if len(self._example_pool) < self.min_annotations:
            raise BackendError(
                f"FewShotLLMBackend needs at least {self.min_annotations} "
                f"annotations but only {len(self._example_pool)} are available."
            )

        examples = self._select_examples(n=25)
        prompt = self._build_fewshot_prompt(examples, sentences)

        # Use rubric-injected system prompt if available
        system = SYSTEM_PROMPT
        if self._rubric:
            system = RUBRIC_PROMPT_TEMPLATE.format(rubric=self._rubric)

        resp = await self._llm.chat_json(
            user_message=prompt,
            system_message=system,
        )

        scores = resp.get("scores", [])

        scored: list[ScoredSentence] = []
        for entry in scores:
            idx = entry.get("index", -1)
            if 1 <= idx <= len(sentences):
                sent = sentences[idx - 1]
                scored.append(
                    ScoredSentence(
                        sentence_id=sent["id"],
                        text=sent["text"],
                        score=float(entry.get("score", 0.5)),
                        explanation=entry.get("reasoning"),
                    )
                )

        scored.sort(key=lambda s: s.score, reverse=True)
        if n_to_score is not None:
            scored = scored[:n_to_score]
        return scored

    def needs_retraining(self) -> bool:
        """Always ``False`` — just re-initialize with more examples."""
        return False

    async def get_explanations(
        self, scored: list[ScoredSentence]
    ) -> list[ScoredSentence]:
        """For sentences without an explanation, batch-ask the LLM to explain."""
        missing = [(i, s) for i, s in enumerate(scored) if not s.explanation]

        if not missing:
            return scored

        lines: list[str] = []
        for idx, s in missing:
            lines.append(f"{idx + 1}. [{s.score:.2f}] {s.text}")

        prompt = EXPLANATION_TEMPLATE.format(scored_sentences="\n".join(lines))

        resp = await self._llm.chat_json(
            user_message=prompt,
            system_message=EXPLANATION_SYSTEM,
        )

        exp_map: dict[int, str] = {}
        for entry in resp.get("explanations", []):
            exp_map[entry.get("index", -1)] = entry.get("explanation", "")

        for orig_idx, s in missing:
            s.explanation = exp_map.get(orig_idx + 1, "")

        return scored

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    # ------------------------------------------------------------------
    # Internal helpers (unchanged from original — same diversity logic)
    # ------------------------------------------------------------------

    def _select_examples(self, n: int = 25) -> list[dict[str, Any]]:
        """Select diverse examples from the annotation pool."""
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
        """Pick up to *limit* items while encouraging pattern diversity."""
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

    def _build_fewshot_prompt(
        self,
        examples: list[dict[str, Any]],
        candidates: list[dict],
    ) -> str:
        """Format examples and candidates into a structured prompt."""
        example_lines: list[str] = []
        for ex in examples:
            label = "WORTH LEARNING" if ex.get("label") else "NOT WORTH LEARNING"
            text = ex.get("text", "")
            example_lines.append(f'- "{text}" -> {label}')

        candidate_lines: list[str] = []
        for i, cand in enumerate(candidates, start=1):
            candidate_lines.append(f"{i}. {cand['text']}")

        return FEWSHOT_TEMPLATE.format(
            examples="\n".join(example_lines),
            candidates="\n".join(candidate_lines),
        )
