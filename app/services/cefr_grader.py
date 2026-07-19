"""CEFR difficulty grading service using LLM classification.

Assigns a CEFR level (A1–C2) to English sentences by prompting an LLM
with level descriptors and examples.

Usage::

    from app.services.cefr_grader import CEFRGrader

    grader = CEFRGrader()
    level = await grader.grade_sentence("Better late than never.")
    # → "B1"

    results = await grader.grade_batch([
        {"id": "s1", "text": "Hi."},
        {"id": "s2", "text": "We were denied access to the building."},
    ])
    # → [{"sentence_id": "s1", "cefr_level": "A1"}, ...]
"""

from __future__ import annotations

import logging
from typing import Any

from app.services.llm_client import LLMClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CEFR level descriptors — fed to the LLM for classification
# ---------------------------------------------------------------------------

CEFR_DESCRIPTORS = """CEFR Levels for English (Common European Framework of Reference):

- A1 (Beginner): Basic phrases, simple present tense, common everyday words.
  Very short sentences. Introductions, greetings, simple questions.
  Example: "Hello, how are you?"

- A2 (Elementary): Simple sentences, basic tenses (present/past/future simple),
  routine topics (shopping, family, work). Some modal verbs (can, must).
  Example: "I went to the store yesterday."

- B1 (Intermediate): Connected text on familiar topics. Can express opinions,
  describe experiences, handle most travel situations. Some complex structures.
  Example: "I think we should consider other options before making a decision."

- B2 (Upper Intermediate): Complex ideas, abstract topics, idiomatic expressions.
  Can interact with native speakers fluently. Subordinate clauses, passive voice.
  Example: "Had I known about the traffic, I would have left earlier."

- C1 (Advanced): Sophisticated structures, nuanced meaning, academic or
  professional language. Implicit meaning, irony, cultural references.
  Example: "The notion that economic growth alone can address systemic
  inequality has been comprehensively refuted."

- C2 (Proficient): Near-native complexity, subtle nuances, highly idiomatic.
  Can summarize complex information from multiple sources effortlessly.
  Example: "For all his protestations to the contrary, his actions
  betrayed a deep-seated ambivalence that no amount of rhetoric could disguise."
"""

SYSTEM_PROMPT = f"""You are a CEFR difficulty grader for English sentences.
Analyze the vocabulary, grammar structures, sentence length, and overall
complexity of each sentence. Assign the most appropriate CEFR level.

{CEFR_DESCRIPTORS}

IMPORTANT: Return ONLY a valid JSON object. No explanations, no markdown."""

# ---------------------------------------------------------------------------
# CEFRGrader
# ---------------------------------------------------------------------------


class CEFRGrader:
    """Classify English sentence difficulty using an LLM.

    Parameters
    ----------
    client:
        An optional pre-configured :class:`LLMClient`.  When omitted, a
        default client is created from settings.
    """

    # Valid CEFR levels
    VALID_LEVELS: frozenset[str] = frozenset({"A1", "A2", "B1", "B2", "C1", "C2"})

    def __init__(self, client: LLMClient | None = None) -> None:
        self._client = client or LLMClient()

    # ------------------------------------------------------------------
    # Single-sentence grading
    # ------------------------------------------------------------------

    async def grade_sentence(self, text: str) -> str:
        """Grade a single sentence and return its CEFR level.

        Args:
            text: The sentence text to classify.

        Returns:
            One of ``"A1"``, ``"A2"``, ``"B1"``, ``"B2"``, ``"C1"``,
            ``"C2"``.  Returns ``"B1"`` as a safe default on parse
            failure.
        """
        user_prompt = (
            f"Classify this sentence into ONE CEFR level (A1/A2/B1/B2/C1/C2).\n\n"
            f'Sentence: "{text}"\n\n'
            f'Respond with: {{"level": "B1"}}'
        )

        try:
            result = await self._client.chat_json(
                user_message=user_prompt,
                system_message=SYSTEM_PROMPT,
                temperature=0.1,
                max_tokens=64,
            )
            level = str(result.get("level", "B1")).strip().upper()
            if level in self.VALID_LEVELS:
                return level
            logger.warning("Invalid CEFR level %r for text: %s", level, text[:80])
            return "B1"
        except Exception:
            logger.exception("Failed to grade sentence: %s", text[:80])
            return "B1"

    # ------------------------------------------------------------------
    # Batch grading (multiple sentences in one LLM call)
    # ------------------------------------------------------------------

    async def grade_batch(
        self,
        sentences: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        """Grade multiple sentences efficiently in a single LLM call.

        Args:
            sentences: A list of dicts, each with keys ``"id"`` (unique
                identifier) and ``"text"`` (the sentence string).

        Returns:
            A list of dicts, each with keys ``"sentence_id"`` and
            ``"cefr_level"``, in the same order as the input.
        """
        if not sentences:
            return []

        # Build a compact JSON representation of the sentences
        import json

        sentences_json = json.dumps(
            [
                {"id": s["id"], "text": s["text"]}
                for s in sentences
            ],
            ensure_ascii=False,
        )

        user_prompt = (
            "Classify each sentence below into ONE CEFR level "
            "(A1/A2/B1/B2/C1/C2).\n\n"
            f"SENTENCES:\n{sentences_json}\n\n"
            'Respond with: {"results": [{"id": "...", "level": "B1"}, ...]}'
        )

        try:
            result = await self._client.chat_json(
                user_message=user_prompt,
                system_message=SYSTEM_PROMPT,
                temperature=0.1,
                max_tokens=2048,
            )

            raw_results: list[dict[str, Any]] = result.get("results", [])
            output: list[dict[str, Any]] = []

            # Build a lookup for order preservation
            raw_by_id: dict[str, str] = {}
            for r in raw_results:
                level = str(r.get("level", "B1")).strip().upper()
                if level not in self.VALID_LEVELS:
                    level = "B1"
                raw_by_id[str(r.get("id", ""))] = level

            for s in sentences:
                sid = s["id"]
                level = raw_by_id.get(sid, "B1")
                output.append({"sentence_id": sid, "cefr_level": level})

            return output

        except Exception:
            logger.exception("Failed to grade batch of %d sentences", len(sentences))
            # Fall back to B1 for all
            return [
                {"sentence_id": s["id"], "cefr_level": "B1"}
                for s in sentences
            ]
