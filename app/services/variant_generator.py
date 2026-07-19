"""Sentence variant generation service using LLM.

Generates multiple variations of a sentence for language learning:
- Synonym substitution (same meaning, different words)
- Simplified version (easier CEFR level)
- Formal/casual register shift
- Different scenario (same grammar pattern, different context)
"""

from __future__ import annotations

import logging
from typing import Any

from app.services.llm_client import LLMClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a sentence variant generator for English learners.
Given a sentence, generate 4 types of variants:

1. synonym: Same meaning, different words (synonym substitution). Keep similar
   complexity level.
2. simpler: A simpler version that a learner at a lower CEFR level could understand.
   Use more common vocabulary and simpler grammar.
3. formal: A more formal version suitable for academic or professional contexts.
   (If already very formal, make it casual instead.)
4. scenario: Same grammar pattern or key phrase, but applied to a completely
   different everyday scenario or topic.

Rules:
- Each variant must be a complete, natural English sentence.
- Preserve the core meaning for synonym/simpler/formal.
- The scenario variant should demonstrate the same grammatical structure
  in a new context.
- Keep each variant under 200 characters.

Return ONLY a JSON object:
{"variants": [{"type": "synonym", "text": "..."}, {"type": "simpler", "text": "..."}, {"type": "formal", "text": "..."}, {"type": "scenario", "text": "..."}]}"""


# ---------------------------------------------------------------------------
# VariantGenerator
# ---------------------------------------------------------------------------


class VariantGenerator:
    """Generate sentence variants for language learning.

    Parameters
    ----------
    client:
        An optional pre-configured :class:`LLMClient`.
    """

    VARIANT_TYPES = ("synonym", "simpler", "formal", "scenario")

    def __init__(self, client: LLMClient | None = None) -> None:
        self._client = client or LLMClient()

    async def generate(self, sentence_text: str) -> list[dict[str, str]]:
        """Generate all 4 variant types for a sentence.

        Args:
            sentence_text: The source sentence.

        Returns:
            List of variant dicts, each with ``"type"`` and ``"text"`` keys.
        """
        user_prompt = (
            f'Generate 4 variants for this sentence:\n\n"{sentence_text}"\n\n'
            f"Respond with the JSON object containing all 4 variant types."
        )

        try:
            result = await self._client.chat_json(
                user_message=user_prompt,
                system_message=SYSTEM_PROMPT,
                temperature=0.7,
                max_tokens=1024,
            )

            variants = result.get("variants", [])
            validated: list[dict[str, str]] = []
            seen_types: set[str] = set()

            for v in variants:
                vtype = str(v.get("type", "")).lower()
                text = str(v.get("text", "")).strip()

                if not text or vtype in seen_types:
                    continue
                if vtype not in self.VARIANT_TYPES:
                    continue

                validated.append({"type": vtype, "text": text})
                seen_types.add(vtype)

            return validated

        except Exception:
            logger.exception("Failed to generate variants for: %s", sentence_text[:80])
            return []

    async def generate_batch(
        self,
        sentences: list[dict[str, str]],
    ) -> dict[str, list[dict[str, str]]]:
        """Generate variants for multiple sentences in one LLM call.

        Args:
            sentences: List of dicts with ``"id"`` and ``"text"`` keys.

        Returns:
            Dict mapping sentence_id → list of variant dicts.
        """
        if not sentences:
            return {}

        import json

        sentences_json = json.dumps(
            [{"id": s["id"], "text": s["text"]} for s in sentences],
            ensure_ascii=False,
        )

        user_prompt = (
            f"Generate 4 variants for each sentence below.\n\n"
            f"SENTENCES:\n{sentences_json}\n\n"
            f'Respond: {{"results": [{{"sentence_id": "...", "variants": [{{"type": "synonym", "text": "..."}}, ...]}}, ...]}}'
        )

        try:
            result = await self._client.chat_json(
                user_message=user_prompt,
                system_message=SYSTEM_PROMPT,
                temperature=0.7,
                max_tokens=4096,
            )

            output: dict[str, list[dict[str, str]]] = {}
            for entry in result.get("results", []):
                sid = str(entry.get("sentence_id", ""))
                variants = entry.get("variants", [])
                validated: list[dict[str, str]] = []
                seen_types: set[str] = set()

                for v in variants:
                    vtype = str(v.get("type", "")).lower()
                    text = str(v.get("text", "")).strip()

                    if not text or vtype in seen_types:
                        continue
                    if vtype not in self.VARIANT_TYPES:
                        continue

                    validated.append({"type": vtype, "text": text})
                    seen_types.add(vtype)

                output[sid] = validated

            return output

        except Exception:
            logger.exception("Failed to generate variant batch (%d sentences)", len(sentences))
            return {}
