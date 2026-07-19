"""Context summary service for generating scene/situation descriptions.

Given a target sentence and its surrounding context from the same source file,
asks the configured LLM to produce a one-sentence summary of the scene or
situation in which the line is spoken.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.sentence import Sentence

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT: str = (
    "You are an expert at understanding dialogue and narrative context "
    "from movies, TV shows, and other media.  Given the lines before and "
    "after a target sentence, write a ONE-SENTENCE summary in English "
    "describing the scene or situation in which the target line is spoken.  "
    "Focus on: what is happening, who is involved (if clear from context), "
    "and the emotional or dramatic tone.  Be specific and concise — no more "
    "than one sentence."
)

USER_TEMPLATE: str = (
    "Context (previous lines):\n"
    "{context_before}\n\n"
    "🎯 TARGET LINE: \"{target}\"\n\n"
    "Context (following lines):\n"
    "{context_after}\n\n"
    "Scene summary (one sentence):"
)


# ---------------------------------------------------------------------------
# Context summarizer
# ---------------------------------------------------------------------------


class ContextSummarizer:
    """Service that fetches context sentences from the database and uses an LLM
    to generate scene summaries."""

    def __init__(self) -> None:
        from app.services.llm_client import LLMClient

        self._llm = LLMClient()

    # ------------------------------------------------------------------
    # Database helpers
    # ------------------------------------------------------------------

    async def get_context(
        self,
        db: AsyncSession,
        sentence_id: str,
        n_before: int = 3,
        n_after: int = 3,
    ) -> dict[str, Any]:
        """Fetch *n_before* and *n_after* neighbouring sentences for *sentence_id*.

        Returns
        -------
        dict
            ``{sentence_id, text, context_before: [str, …],
               context_after: [str, …], source_file_id, index}``
        """
        # Load the target sentence
        target_stmt = select(Sentence).where(Sentence.id == sentence_id)
        target_result = await db.execute(target_stmt)
        target: Sentence | None = target_result.scalar_one_or_none()

        if target is None:
            raise ValueError(f"Sentence not found: {sentence_id}")

        source_id = target.source_file_id
        target_index = target.index

        # Fetch previous N sentences
        before_stmt = (
            select(Sentence)
            .where(
                Sentence.source_file_id == source_id,
                Sentence.index < target_index,
            )
            .order_by(Sentence.index.desc())
            .limit(n_before)
        )
        before_result = await db.execute(before_stmt)
        # Reverse to get chronological order
        before = [s.text for s in reversed(before_result.scalars().all())]

        # Fetch following N sentences
        after_stmt = (
            select(Sentence)
            .where(
                Sentence.source_file_id == source_id,
                Sentence.index > target_index,
            )
            .order_by(Sentence.index.asc())
            .limit(n_after)
        )
        after_result = await db.execute(after_stmt)
        after = [s.text for s in after_result.scalars().all()]

        return {
            "sentence_id": target.id,
            "text": target.text,
            "context_before": before,
            "context_after": after,
            "source_file_id": source_id,
            "index": target_index,
        }

    # ------------------------------------------------------------------
    # Summarization
    # ------------------------------------------------------------------

    async def summarize(
        self,
        target_text: str,
        context_before: list[str],
        context_after: list[str],
    ) -> str:
        """Ask the LLM to write a one-sentence scene summary.

        Parameters
        ----------
        target_text : str
            The line being analysed.
        context_before : list[str]
            The N lines preceding the target.
        context_after : list[str]
            The N lines following the target.

        Returns
        -------
        str
            A one-sentence summary of the scene.
        """
        before_str = "\n".join(f"- {line}" for line in context_before) or "(none)"
        after_str = "\n".join(f"- {line}" for line in context_after) or "(none)"

        prompt = USER_TEMPLATE.format(
            context_before=before_str,
            target=target_text,
            context_after=after_str,
        )

        resp = await self._llm.chat(
            user_message=prompt,
            system_message=SYSTEM_PROMPT,
            max_tokens=256,
            temperature=0.4,
        )

        return resp.text.strip()

    async def summarize_from_context(
        self,
        db: AsyncSession,
        sentence_id: str,
        n_before: int = 3,
        n_after: int = 3,
    ) -> dict[str, Any]:
        """Full pipeline: fetch context, generate summary, return everything.

        Returns
        -------
        dict
            ``{sentence_id, text, context_before, context_after, summary}``
        """
        ctx = await self.get_context(db, sentence_id, n_before, n_after)
        summary = await self.summarize(
            target_text=ctx["text"],
            context_before=ctx["context_before"],
            context_after=ctx["context_after"],
        )

        return {
            "sentence_id": ctx["sentence_id"],
            "text": ctx["text"],
            "context_before": ctx["context_before"],
            "context_after": ctx["context_after"],
            "summary": summary,
        }

    async def batch_summarize(
        self,
        db: AsyncSession,
        sentence_ids: list[str],
        n_before: int = 3,
        n_after: int = 3,
    ) -> list[dict[str, Any]]:
        """Summarize multiple sentences concurrently.

        Parameters
        ----------
        db : AsyncSession
        sentence_ids : list[str]
        n_before : int
        n_after : int

        Returns
        -------
        list[dict]
            One result dict per sentence, in the same order as *sentence_ids*.
            Sentences that fail to summarize get ``summary: null`` and an
            ``error`` field.
        """
        import asyncio

        async def _safe_summarize(sid: str) -> dict[str, Any]:
            try:
                return await self.summarize_from_context(db, sid, n_before, n_after)
            except Exception as exc:
                logger.error("Failed to summarize sentence %s: %s", sid, exc)
                return {
                    "sentence_id": sid,
                    "text": "",
                    "context_before": [],
                    "context_after": [],
                    "summary": None,
                    "error": str(exc),
                }

        tasks = [asyncio.create_task(_safe_summarize(sid)) for sid in sentence_ids]
        return await asyncio.gather(*tasks)
