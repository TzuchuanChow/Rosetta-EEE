"""Personal rubric generation from user annotations.

Analyzes all user annotations and generates a natural-language rubric
describing the user's criteria for "worth learning" sentences. The rubric
is injected into Backend A's system prompt to replace the generic teacher
criteria.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.services.llm_client import LLMClient

logger = logging.getLogger(__name__)

RUBRIC_SYSTEM_PROMPT = """You are a rubric generator for a language learning system.
Given a list of sentences that a user has annotated as "worth learning"
and "not worth learning", write a concise scoring rubric that captures
the user's personal preferences.

Analyze patterns in:
- Vocabulary level (common vs. uncommon words)
- Sentence structure (simple vs. complex grammar)
- Idiomatic expressions vs. literal language
- Cultural references
- Practical utility of the sentence
- What patterns distinguish the user's positives from negatives

Output a rubric that is 2-4 paragraphs describing what this specific user
finds worth learning. Use natural language — this will be injected into
an LLM prompt as the user's scoring criteria.

Respond with JSON: {"rubric": "The scoring rubric text here..."}"""


class RubricGenerator:
    """Generate personalized scoring rubrics from user annotations.

    Parameters
    ----------
    client:
        An optional pre-configured :class:`LLMClient`.
    """

    def __init__(self, client: LLMClient | None = None) -> None:
        self._client = client or LLMClient()

    async def generate(self, annotations: list[dict]) -> str:
        """Generate a rubric from all annotations.

        Args:
            annotations: List of annotation dicts, each with ``text``,
                ``label`` (bool), and optionally ``reason``.

        Returns:
            A natural-language rubric string describing the user's
            selection criteria.
        """
        if not annotations:
            return "No annotations available for rubric generation."

        positives = [a for a in annotations if a.get("label")]
        negatives = [a for a in annotations if not a.get("label")]

        # Sample up to 20 of each for the prompt
        pos_samples = [a.get("text", "") for a in positives[:20]]
        neg_samples = [a.get("text", "") for a in negatives[:20]]

        user_prompt = (
            f"User's WORTH LEARNING sentences ({len(positives)} total):\n"
            + "\n".join(f'- "{t}"' for t in pos_samples)
            + f"\n\nUser's NOT WORTH LEARNING sentences ({len(negatives)} total):\n"
            + "\n".join(f'- "{t}"' for t in neg_samples)
            + "\n\nWrite a scoring rubric that captures this user's criteria."
        )

        try:
            result = await self._client.chat_json(
                user_message=user_prompt,
                system_message=RUBRIC_SYSTEM_PROMPT,
                temperature=0.5,
                max_tokens=1024,
            )
            rubric = str(result.get("rubric", "")).strip()
            if not rubric:
                return "Default rubric: score sentences by vocabulary richness, grammatical complexity, and practical utility."
            return rubric
        except Exception:
            logger.exception("Failed to generate rubric")
            return "Default rubric: score sentences by vocabulary richness, grammatical complexity, and practical utility."