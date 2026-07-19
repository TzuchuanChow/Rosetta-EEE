"""Vocabulary extraction service using LLM for dictionary-style definitions.

Extracts meaningful vocabulary items from sentences and provides:
- Lemma (base form) and part-of-speech tagging
- Bilingual definitions (English → Chinese by default)
- CEFR difficulty level per word
- Multi-word expression detection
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

SYSTEM_PROMPT = """You are a vocabulary extraction expert for English learners.
For each word or phrase in the sentence that is worth learning:

1. Extract the word/phrase as it appears in the sentence
2. Provide the lemma (base dictionary form)
3. Tag the part of speech (noun, verb, adj, adv, prep, conj, phrase, idiom)
4. Write a concise definition in Chinese (zh)
5. Assign a CEFR level (A1-C2) for this specific word/phrase
6. Mark if it's a multi-word expression (is_phrase: true)

Focus on:
- Uncommon or advanced words (B1+)
- Idiomatic expressions and phrasal verbs
- Domain-specific terminology
- Words with nuanced meanings in context

Skip:
- Very common function words (the, a, is, of, to, and, etc.)
- Names of people/places
- Numbers and dates

Return ONLY a JSON object: {"words": [{"word": "...", "lemma": "...", "pos": "...", "definition": "...", "cefr_level": "B1", "is_phrase": false}]}"""


# ---------------------------------------------------------------------------
# VocabExtractor
# ---------------------------------------------------------------------------


class VocabExtractor:
    """Extract vocabulary items from sentences using LLM.

    Parameters
    ----------
    client:
        An optional pre-configured :class:`LLMClient`.  When omitted, a
        default client is created from settings.
    """

    def __init__(self, client: LLMClient | None = None) -> None:
        self._client = client or LLMClient()

    async def extract(
        self,
        sentence_text: str,
        definition_lang: str = "zh",
        min_cefr: str = "A1",
    ) -> list[dict[str, Any]]:
        """Extract vocabulary items from a single sentence.

        Args:
            sentence_text: The sentence to analyze.
            definition_lang: Language for definitions (default "zh").
            min_cefr: Minimum CEFR level to include (default "A1").

        Returns:
            A list of vocabulary item dicts with keys: word, lemma, pos,
            definition, cefr_level, is_phrase.
        """
        user_prompt = (
            f'Extract vocabulary from this sentence: "{sentence_text}"\n'
            f"Definition language: {definition_lang}\n"
            f"Minimum CEFR level to include: {min_cefr}\n"
        )

        try:
            result = await self._client.chat_json(
                user_message=user_prompt,
                system_message=SYSTEM_PROMPT,
                temperature=0.2,
                max_tokens=1024,
            )

            words = result.get("words", [])
            # Validate each item
            validated: list[dict[str, Any]] = []
            for w in words:
                if not w.get("word"):
                    continue
                validated.append({
                    "word": str(w["word"]),
                    "lemma": str(w.get("lemma", w["word"])),
                    "pos": str(w.get("pos", "")),
                    "definition": str(w.get("definition", "")),
                    "cefr_level": str(w.get("cefr_level", "B1")).upper(),
                    "is_phrase": bool(w.get("is_phrase", False)),
                })

            return validated

        except Exception:
            logger.exception("Failed to extract vocab from: %s", sentence_text[:80])
            return []

    async def extract_batch(
        self,
        sentences: list[dict[str, str]],
        definition_lang: str = "zh",
    ) -> dict[str, list[dict[str, Any]]]:
        """Extract vocabulary from multiple sentences in one LLM call.

        Args:
            sentences: List of dicts with keys ``"id"`` and ``"text"``.
            definition_lang: Language for definitions.

        Returns:
            Dict mapping sentence_id → list of vocabulary items.
        """
        if not sentences:
            return {}

        sentences_json = json.dumps(
            [{"id": s["id"], "text": s["text"]} for s in sentences],
            ensure_ascii=False,
        )

        user_prompt = (
            f"Extract vocabulary from each sentence below.\n"
            f"Definition language: {definition_lang}\n\n"
            f"SENTENCES:\n{sentences_json}\n\n"
            f'Respond: {{"results": [{{"sentence_id": "...", "words": [...]}}, ...]}}'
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
                words = entry.get("words", [])
                validated: list[dict[str, Any]] = []
                for w in words:
                    if not w.get("word"):
                        continue
                    validated.append({
                        "word": str(w["word"]),
                        "lemma": str(w.get("lemma", w["word"])),
                        "pos": str(w.get("pos", "")),
                        "definition": str(w.get("definition", "")),
                        "cefr_level": str(w.get("cefr_level", "B1")).upper(),
                        "is_phrase": bool(w.get("is_phrase", False)),
                    })
                output[sid] = validated

            return output

        except Exception:
            logger.exception("Failed to extract vocab batch (%d sentences)", len(sentences))
            return {}
