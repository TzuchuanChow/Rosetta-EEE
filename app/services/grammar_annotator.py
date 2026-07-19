"""Grammar point annotation service using LLM.

Identifies grammar patterns in sentences and provides descriptive
annotations for language learners.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.services.llm_client import LLMClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a grammar annotation expert for English learners.
Analyze each sentence and identify the key grammar patterns it demonstrates.

For each pattern found, provide:
- pattern_name: A standard name (e.g. "Third Conditional", "Passive Voice",
  "Relative Clause", "Present Perfect Continuous", "Subjunctive Mood",
  "Inverted Conditional", "Cleft Sentence", "Phrasal Verb", etc.)
- description: Explain how this grammar pattern is used IN THIS SPECIFIC
  sentence. Reference the exact words/phrases from the sentence.
- example: Create a new example sentence that uses the same grammar pattern
  in a different context.
- cefr_level: The CEFR level where this grammar pattern is typically taught
  (A1-C2).
- category: Broad grammatical category (tense, clause, voice, mood, article,
  preposition, conjunction, modal, conditional, inversion, other).

Focus on patterns that are:
1. Grammatically interesting or complex (B1+)
2. Non-obvious to learners
3. Representative of a reusable pattern

Do NOT annotate:
- Simple present/past tense (unless used in an interesting way)
- Basic word order
- Obvious article usage

Return ONLY a JSON object:
{"patterns": [{"pattern_name": "...", "description": "...", "example": "...", "cefr_level": "B2", "category": "conditional"}]}"""


# ---------------------------------------------------------------------------
# GrammarAnnotator
# ---------------------------------------------------------------------------


class GrammarAnnotator:
    """Identify grammar patterns in sentences for learning.

    Parameters
    ----------
    client:
        An optional pre-configured :class:`LLMClient`.
    """

    def __init__(self, client: LLMClient | None = None) -> None:
        self._client = client or LLMClient()

    async def annotate(self, sentence_text: str) -> list[dict[str, Any]]:
        """Identify grammar patterns in a single sentence.

        Args:
            sentence_text: The sentence to analyze.

        Returns:
            List of grammar pattern dicts.
        """
        user_prompt = (
            f'Identify grammar patterns in this sentence:\n\n"{sentence_text}"\n\n'
            f"Return the JSON with patterns found."
        )

        try:
            result = await self._client.chat_json(
                user_message=user_prompt,
                system_message=SYSTEM_PROMPT,
                temperature=0.2,
                max_tokens=1024,
            )

            patterns = result.get("patterns", [])
            validated: list[dict[str, Any]] = []
            for p in patterns:
                name = str(p.get("pattern_name", "")).strip()
                desc = str(p.get("description", "")).strip()
                if not name or not desc:
                    continue
                validated.append({
                    "pattern_name": name,
                    "description": desc,
                    "example": str(p.get("example", "")).strip() or None,
                    "cefr_level": str(p.get("cefr_level", "B1")).upper(),
                    "category": str(p.get("category", "other")).lower(),
                })

            return validated

        except Exception:
            logger.exception("Failed to annotate grammar: %s", sentence_text[:80])
            return []

    async def annotate_batch(
        self,
        sentences: list[dict[str, str]],
    ) -> dict[str, list[dict[str, Any]]]:
        """Annotate multiple sentences in one LLM call.

        Args:
            sentences: List of dicts with ``"id"`` and ``"text"`` keys.

        Returns:
            Dict mapping sentence_id → list of grammar pattern dicts.
        """
        if not sentences:
            return {}

        sentences_json = json.dumps(
            [{"id": s["id"], "text": s["text"]} for s in sentences],
            ensure_ascii=False,
        )

        user_prompt = (
            f"Identify grammar patterns for each sentence below.\n\n"
            f"SENTENCES:\n{sentences_json}\n\n"
            f'Respond: {{"results": [{{"sentence_id": "...", "patterns": [...]}}, ...]}}'
        )

        try:
            result = await self._client.chat_json(
                user_message=user_prompt,
                system_message=SYSTEM_PROMPT,
                temperature=0.2,
                max_tokens=4096,
            )

            output: dict[str, list[dict[str, Any]]] = {}
            for entry in result.get("results", []):
                sid = str(entry.get("sentence_id", ""))
                patterns = entry.get("patterns", [])
                validated: list[dict[str, Any]] = []
                for p in patterns:
                    name = str(p.get("pattern_name", "")).strip()
                    desc = str(p.get("description", "")).strip()
                    if not name or not desc:
                        continue
                    validated.append({
                        "pattern_name": name,
                        "description": desc,
                        "example": str(p.get("example", "")).strip() or None,
                        "cefr_level": str(p.get("cefr_level", "B1")).upper(),
                        "category": str(p.get("category", "other")).lower(),
                    })
                output[sid] = validated

            return output

        except Exception:
            logger.exception("Failed to annotate grammar batch (%d sentences)", len(sentences))
            return {}
