"""
Backend C: SetFit Fine-Tuned Classifier.

Fine-tunes a sentence-transformers model on user annotations using SetFit
for few-shot text classification.  SetFit trains a lightweight classification
head on top of a frozen sentence-transformer, enabling strong performance
with very few labeled examples.

Data augmentation via Claude is used when available to boost the effective
training set size, especially helpful with the tiny annotation budgets
typical of SetFit (as few as 8 examples per class).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

from app.backends.base import BackendError, InsufficientDataError, ScoredSentence, ScoringBackend

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Graceful import for setfit (only needed when actually training)
# ---------------------------------------------------------------------------

try:
    from setfit import SetFitModel, Trainer, TrainingArguments
    HAS_SETFIT = True
except ImportError:
    HAS_SETFIT = False
    SetFitModel = None  # type: ignore[assignment]
    Trainer = None  # type: ignore[assignment]
    TrainingArguments = None  # type: ignore[assignment]

try:
    from sklearn.model_selection import train_test_split as _train_test_split
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    _train_test_split = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Prompt constants for data augmentation & explanation
# ---------------------------------------------------------------------------

AUGMENT_SYSTEM_PROMPT = (
    "You are an expert linguist and language teacher.  Your task is to "
    "generate sentences that are stylistically and structurally similar to a "
    "given example, but use different vocabulary and cover a different topic. "
    "The goal is to produce diverse training data for a text classifier."
)

AUGMENT_TEMPLATE = (
    "Generate {n_variants} sentences that are stylistically and structurally "
    "similar to the following example, but with different vocabulary and "
    "topic.  Preserve the sentence length, complexity, and overall tone.\n\n"
    'Example: "{example}"\n\n'
    "Return ONLY a JSON array of strings.  Do not include any other text, "
    "markdown, or code fences."
)

EXPLANATION_SYSTEM = (
    "You are an expert English language teacher.  Explain concisely why each "
    "sentence below might be worth learning (or not) for an English learner.  "
    "Focus on vocabulary, grammar, idiomatic expressions, and natural phrasing."
)

EXPLANATION_TEMPLATE = (
    "The following sentences received uncertain classification scores "
    "(near 0.5).  For each one, write a very short explanation (1-2 "
    "sentences) of its potential learning value.\n\n"
    "{sentences}\n\n"
    "Respond with **only** a JSON object:\n"
    '{{"explanations": [{{"index": 1, "explanation": "..."}}, ...]}}\n\n'
    "Do not include any other text, markdown, or code fences."
)

UNCERTAIN_LOW = 0.35
UNCERTAIN_HIGH = 0.65


# ---------------------------------------------------------------------------
# SetFitClassifierBackend
# ---------------------------------------------------------------------------


class SetFitClassifierBackend(ScoringBackend):
    """SetFit few-shot classifier backend.

    Fine-tunes a ``sentence-transformers/all-MiniLM-L6-v2`` model on user
    annotations.  When a Claude API key is available, training data is
    augmented by generating syntactically similar variants of positive
    examples, which substantially boosts accuracy with tiny datasets.

    The model is re-trained whenever ``needs_retraining()`` returns ``True``
    (every 20 new annotations).  Each training run produces a new versioned
    checkpoint under ``model_dir``.
    """

    name = "setfit_classifier"
    min_annotations = 16  # At least 8 per class

    def __init__(
        self,
        api_key: str | None = None,
        model_dir: str | Path = "./data/models",
    ) -> None:
        self._model_dir = Path(model_dir)
        self._model: Any = None
        self._is_ready = False
        self._is_trained = False
        self._annotations_since_train = 0
        self._llm_client = None
        if api_key:
            from app.services.llm_client import LLMClient
            self._llm_client = LLMClient(api_key=api_key)
        self._version = 0

    # ------------------------------------------------------------------
    # ScoringBackend interface
    # ------------------------------------------------------------------

    async def initialize(self, annotations: list[dict]) -> None:
        """Fine-tune a SetFit model on (optionally augmented) annotations.

        Requires at least 8 positive and 8 negative examples.  If a Claude
        API key was provided, positive examples are augmented to produce
        roughly 5x more training data.

        Parameters
        ----------
        annotations : list[dict]
            Each dict must contain ``sentence_id``, ``text``, ``label``
            (bool), and ``annotated_at``.
        """
        if not HAS_SETFIT:
            raise BackendError(
                "SetFit is not installed.  Install it with:\n"
                "  pip install setfit scikit-learn"
            )

        self._ensure_model_dir()

        # Extract and validate (text, label) pairs.
        texts: list[str] = []
        labels: list[int] = []
        for ann in annotations:
            texts.append(ann["text"])
            labels.append(1 if ann.get("label") else 0)

        n_pos = sum(labels)
        n_neg = len(labels) - n_pos

        if n_pos < 8:
            raise InsufficientDataError(
                f"SetFitClassifierBackend needs at least 8 positive annotations, "
                f"but only {n_pos} are available.  Annotate {8 - n_pos} more "
                f"positive examples."
            )
        if n_neg < 8:
            raise InsufficientDataError(
                f"SetFitClassifierBackend needs at least 8 negative annotations, "
                f"but only {n_neg} are available.  Annotate {8 - n_neg} more "
                f"negative examples."
            )

        # ---- Data augmentation via Claude (if available) ----
        augmented_texts: list[str] = list(texts)
        augmented_labels: list[int] = list(labels)

        if self._llm_client is not None:
            positive_examples = [t for t, lbl in zip(texts, labels) if lbl == 1]
            try:
                variants = await self._augment_data(positive_examples)
                for variant in variants:
                    augmented_texts.append(variant)
                    augmented_labels.append(1)
                logger.info(
                    "Augmented training data: %d original -> %d total "
                    "(%d synthetic variants).",
                    len(texts),
                    len(augmented_texts),
                    len(variants),
                )
            except Exception as exc:
                logger.warning(
                    "Data augmentation via Claude failed: %s. "
                    "Proceeding with original %d examples.",
                    exc,
                    len(texts),
                )

        # ---- Train / validation split ----
        if HAS_SKLEARN and len(augmented_texts) >= 20:
            split = _train_test_split(
                augmented_texts,
                augmented_labels,
                test_size=0.2,
                random_state=42,
                stratify=augmented_labels,
            )
            train_texts, _val_texts, train_labels, _val_labels = split
        else:
            train_texts = augmented_texts
            train_labels = augmented_labels

        logger.info(
            "Training SetFit on %d examples (validation held out).",
            len(train_texts),
        )

        # ---- Train SetFit model ----
        model = SetFitModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

        # Build a simple HuggingFace Dataset-compatible object from lists.
        from datasets import Dataset as HFDataset

        train_dataset = HFDataset.from_dict({
            "text": train_texts,
            "label": train_labels,
        })

        args = TrainingArguments(
            batch_size=16,
            num_epochs=5,
            use_amp=False,  # CPU-safe; can enable for GPU
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
        )
        trainer.train()

        # ---- Save versioned checkpoint ----
        save_path = self._model_path(self._version)
        model.save_pretrained(str(save_path))
        logger.info("SetFit model saved to %s", save_path)

        self._model = model
        self._version += 1
        self._is_trained = True
        self._is_ready = True
        self._annotations_since_train = 0

    async def score(
        self,
        sentences: list[dict],
        n_to_score: int | None = None,
    ) -> list[ScoredSentence]:
        """Score *sentences* using the fine-tuned SetFit model.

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
        if not self._is_ready or self._model is None:
            raise BackendError(
                "SetFitClassifierBackend is not initialized. "
                "Call `initialize()` first."
            )

        texts = [s["text"] for s in sentences]

        # predict_proba returns (N, 2) array — column 1 is positive probability.
        proba = self._model.predict_proba(texts)

        # Handle edge case: single-sentence input may return 1-d.
        if proba.ndim == 1:
            proba = proba.reshape(1, -1)

        # Column 0 = negative prob, column 1 = positive prob.
        if proba.shape[1] >= 2:
            scores = proba[:, 1].tolist()
        else:
            # Binary output already just positive scores.
            scores = proba[:, 0].tolist()

        result: list[ScoredSentence] = []
        for sent, score in zip(sentences, scores):
            score_f = float(np.clip(score, 0.0, 1.0))

            # Mark uncertain predictions.
            if UNCERTAIN_LOW < score_f < UNCERTAIN_HIGH:
                explanation = "[UNCERTAIN]"
            else:
                explanation = None

            result.append(
                ScoredSentence(
                    sentence_id=sent["id"],
                    text=sent["text"],
                    score=score_f,
                    explanation=explanation,
                )
            )

        result.sort(key=lambda s: s.score, reverse=True)

        if n_to_score is not None:
            result = result[:n_to_score]

        return result

    def needs_retraining(self) -> bool:
        """Return ``True`` when 20 or more new annotations have accumulated."""
        return self._annotations_since_train >= 20

    async def get_explanations(
        self,
        scored: list[ScoredSentence],
    ) -> list[ScoredSentence]:
        """Add explanations to scored sentences.

        SetFit models are black-box, so explanations are inherently
        post-hoc:

        * **Confident predictions** receive a simple confidence string.
        * **Uncertain predictions** (already marked ``[UNCERTAIN]`` during
          scoring) are sent to Claude for a brief explanation, if available.
        """
        # Separate uncertain sentences that need LLM explanation.
        uncertain: list[tuple[int, ScoredSentence]] = []
        for i, s in enumerate(scored):
            if s.explanation is None:
                # Confident prediction — fill with confidence string.
                s.explanation = f"Classifier confidence: {s.score:.2f}"
            elif s.explanation == "[UNCERTAIN]":
                uncertain.append((i, s))

        if not uncertain:
            return scored

        # If we have Claude, ask for brief explanations of uncertain ones.
        if self._llm_client is not None:
            try:
                lines: list[str] = []
                for idx, s in uncertain:
                    lines.append(f"{idx + 1}. [{s.score:.2f}] {s.text}")

                prompt = EXPLANATION_TEMPLATE.format(
                    sentences="\n".join(lines)
                )

                raw = await self._call_claude_for_explanations(prompt)
                exp_map: dict[int, str] = {}
                for entry in raw:
                    exp_map[entry["index"]] = entry.get("explanation", "")

                for orig_idx, s in uncertain:
                    expl = exp_map.get(orig_idx + 1, "")
                    if expl:
                        s.explanation = f"[UNCERTAIN] {expl}"
                    else:
                        s.explanation = (
                            f"[UNCERTAIN] Classifier confidence: {s.score:.2f}"
                        )
            except Exception as exc:
                logger.warning(
                    "Claude explanation for uncertain predictions failed: %s", exc
                )
                for _idx, s in uncertain:
                    s.explanation = (
                        f"[UNCERTAIN] Classifier confidence: {s.score:.2f}"
                    )
        else:
            for _idx, s in uncertain:
                s.explanation = (
                    f"[UNCERTAIN] Classifier confidence: {s.score:.2f}"
                )

        return scored

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    # ------------------------------------------------------------------
    # Internal helpers — data augmentation
    # ------------------------------------------------------------------

    async def _augment_data(self, positive_examples: list[str]) -> list[str]:
        """Generate synthetic variants of positive examples via Claude.

        For each positive example, 3-5 structurally similar sentences are
        generated with different vocabulary.  This provides roughly 5x more
        training data for the minority-rules positive class.

        Parameters
        ----------
        positive_examples : list[str]
            The original positive-annotated sentences.

        Returns
        -------
        list[str]
            All generated variant sentences.
        """
        if self._llm_client is None:
            return []

        all_variants: list[str] = []
        n_per_example = 4  # midpoint of 3-5

        for example in positive_examples:
            prompt = AUGMENT_TEMPLATE.format(
                n_variants=n_per_example,
                example=example,
            )

            try:
                resp = await self._llm_client.chat(
                    user_message=prompt,
                    system_message=AUGMENT_SYSTEM_PROMPT,
                    max_tokens=1024,
                )

                parsed = self._parse_json_array(resp.text)
                all_variants.extend(parsed[:n_per_example])

            except Exception as exc:
                logger.warning(
                    "Augmentation failed for example '%s...': %s",
                    example[:60],
                    exc,
                )
                # Continue with remaining examples.

        return all_variants

    # ------------------------------------------------------------------
    # Internal helpers — Claude for uncertain explanations
    # ------------------------------------------------------------------

    async def _call_claude_for_explanations(
        self,
        prompt: str,
    ) -> list[dict[str, Any]]:
        """Send a prompt to the LLM and parse the ``explanations`` JSON array."""
        assert self._llm_client is not None

        resp = await self._llm_client.chat_json(
            user_message=prompt,
            system_message=EXPLANATION_SYSTEM,
            max_tokens=2048,
        )

        return resp.get("explanations", [])

    # ------------------------------------------------------------------
    # Internal helpers — JSON parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_json_array(text: str) -> list[str]:
        """Extract a JSON array of strings from *text*.

        Handles common Claude output quirks (code fences, trailing prose).
        """
        import json

        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        # Find the outermost JSON array.
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)

        data = json.loads(cleaned)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON array, got {type(data).__name__}")

        return [str(item) for item in data]

    # ------------------------------------------------------------------
    # Internal helpers — model persistence
    # ------------------------------------------------------------------

    def _model_path(self, version: int | None = None) -> Path:
        """Return the path to a versioned model checkpoint.

        Parameters
        ----------
        version : int | None
            The version number.  If ``None``, returns the latest version
            directory prefix.
        """
        if version is None:
            version = self._version - 1
        return self._model_dir / f"setfit_v{version}"

    def _ensure_model_dir(self) -> None:
        """Create the model directory if it does not exist."""
        self._model_dir.mkdir(parents=True, exist_ok=True)
