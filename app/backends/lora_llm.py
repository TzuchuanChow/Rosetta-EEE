"""
Backend D: QLoRA Fine-Tuned LLM.

Fine-tunes an open-source LLM (Mistral 7B or Llama 3.1 8B) on user
annotations using QLoRA (4-bit quantisation + LoRA adapters).  After
training, the model can score sentences AND generate human-readable
explanations of why each sentence is worth learning (or not).

The actual GPU training is handled by ``training/train_lora.py`` (run
separately).  This backend class handles inference and training-data
preparation only.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from app.backends.base import BackendError, InsufficientDataError, ScoredSentence, ScoringBackend

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Chat-template constants
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert language teacher. Rate how worth learning this English "
    "sentence is for a language learner. Consider: natural phrasing, useful "
    "grammar patterns, idiomatic expressions, real-world applicability, and "
    "whether the sentence structure is worth practicing. Score from 0.0 (not "
    "worth learning) to 1.0 (definitely worth learning). Then explain your "
    "reasoning in 1-2 sentences."
)

USER_TEMPLATE = "Sentence: {text}"

ASSISTANT_TEMPLATE = "Score: {score:.2f} | Reasoning: {reasoning}"

SCORING_USER_TEMPLATE = (
    "Rate the following English sentence for learning value and explain your reasoning.\n\n"
    "{text}"
)

# ---------------------------------------------------------------------------
# Simple template-based explanation generation for training data
# ---------------------------------------------------------------------------

_POSITIVE_TEMPLATES: list[str] = [
    "Contains natural phrasing and practical vocabulary for everyday use.",
    "Demonstrates a useful grammar pattern worth practicing.",
    "Includes idiomatic expressions that are common in real-world English.",
    "Features a sentence structure that builds conversational fluency.",
    "Good example of natural English usage with real-world applicability.",
]

_NEGATIVE_TEMPLATES: list[str] = [
    "Too simple or generic — limited vocabulary and grammar practice value.",
    "Does not introduce useful patterns or expressions for language learning.",
    "Lacks linguistic complexity that would benefit a learner.",
    "Trivial structure that does not challenge or teach anything new.",
    "Contains mostly filler or context-specific content with low transfer value.",
]

_EXPLANATION_TEMPLATES: dict[int, list[str]] = {
    1: _POSITIVE_TEMPLATES,
    0: _NEGATIVE_TEMPLATES,
}


def _generate_explanation(label: int, round_index: int = 0) -> str:
    """Pick a template explanation based on the label."""
    templates = _EXPLANATION_TEMPLATES.get(label, _NEGATIVE_TEMPLATES)
    return templates[round_index % len(templates)]


# ---------------------------------------------------------------------------
# LoRALLMBackend
# ---------------------------------------------------------------------------


class LoRALLMBackend(ScoringBackend):
    """QLoRA fine-tuned LLM backend.

    Fine-tunes an open-source LLM on user annotations using QLoRA for
    efficient GPU training.  Supports Mistral 7B and Llama 3.1 8B as
    base models.  Inference runs in 4-bit to keep memory usage low.

    Training data is prepared by this class and saved as JSON; the
    actual fine-tuning is done by ``training/train_lora.py`` on a GPU
    machine.  Once trained, LoRA adapter weights are loaded at inference
    time.
    """

    name = "lora_llm"
    min_annotations = 30  # more data needed than SetFit for meaningful fine-tuning

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(
        self,
        api_key: str | None = None,
        model_dir: str | Path = "./data/models",
        base_model: str = "mistralai/Mistral-7B-Instruct-v0.3",
    ) -> None:
        self._api_key = api_key  # not used directly; kept for interface consistency

        self._model_dir = Path(model_dir)
        self.base_model_name = base_model

        self._model: Any = None
        self._tokenizer: Any = None
        self._is_trained: bool = False
        self._adapter_path = self._model_dir / "lora_adapters"
        self._adapter_path.mkdir(parents=True, exist_ok=True)
        self._version: int = 0
        self._annotations_since_train: int = 0

        # Stored for retraining checks
        self._n_pos: int = 0
        self._n_neg: int = 0

    # ------------------------------------------------------------------
    # ScoringBackend interface
    # ------------------------------------------------------------------

    async def initialize(self, annotations: list[dict]) -> None:
        """Prepare training data and mark the backend as trained.

        Extracts (text, label) pairs, validates minimum class counts,
        formats chat-template training data, and saves it as JSON for
        the external training script.

        Parameters
        ----------
        annotations : list[dict]
            Each dict must contain ``sentence_id``, ``text``, ``label``
            (bool), and ``annotated_at``.
        """
        texts: list[str] = []
        labels: list[int] = []
        for ann in annotations:
            texts.append(ann["text"])
            labels.append(1 if ann.get("label") else 0)

        n_pos = sum(labels)
        n_neg = len(labels) - n_pos

        if n_pos < 15:
            raise InsufficientDataError(
                f"LoRALLMBackend needs at least 15 positive annotations, "
                f"but only {n_pos} are available.  Annotate {15 - n_pos} "
                f"more positive examples."
            )
        if n_neg < 15:
            raise InsufficientDataError(
                f"LoRALLMBackend needs at least 15 negative annotations, "
                f"but only {n_neg} are available.  Annotate {15 - n_neg} "
                f"more negative examples."
            )

        self._n_pos = n_pos
        self._n_neg = n_neg

        # If already trained and not enough new data, skip re-training prep
        if self._is_trained and self._annotations_since_train < 20:
            self._annotations_since_train += len(annotations)
            logger.info(
                "Skipping training-data preparation: only %d new annotations "
                "since last train (threshold: 20).",
                self._annotations_since_train,
            )
            return

        # ---- Format training data as chat templates ----
        training_data: list[dict[str, Any]] = []
        for i, (text, label) in enumerate(zip(texts, labels)):
            explanation = _generate_explanation(label, i)
            score = 1.0 if label else 0.0

            record = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(text=text)},
                    {
                        "role": "assistant",
                        "content": ASSISTANT_TEMPLATE.format(
                            score=score, reasoning=explanation
                        ),
                    },
                ]
            }
            training_data.append(record)

        # ---- Save training data ----
        data_path = self._adapter_path / f"training_data_v{self._version}.json"
        with open(data_path, "w", encoding="utf-8") as f:
            json.dump(training_data, f, ensure_ascii=False, indent=2)

        logger.info(
            "Training data prepared: %d examples saved to %s. "
            "Run training/train_lora.py with GPU to complete fine-tuning.",
            len(training_data),
            data_path,
        )

        self._is_trained = True
        self._annotations_since_train = 0
        self._version += 1

    async def score(
        self,
        sentences: list[dict],
        n_to_score: int | None = None,
    ) -> list[ScoredSentence]:
        """Score sentences using the fine-tuned LoRA model via batched inference.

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
        if not self._is_trained:
            raise BackendError(
                "Model not trained. Call initialize() with annotations first, "
                "then run training/train_lora.py."
            )

        # Lazy-load the model on first scoring call.
        if self._model is None:
            self._load_model()

        texts = [s["text"] for s in sentences]
        batch_size = 8  # conservative for 4-bit models on modest GPUs

        result: list[ScoredSentence] = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_sentences = sentences[i : i + batch_size]

            prompts = [
                self._format_scoring_prompt(t) for t in batch_texts
            ]
            outputs = self._generate_batch(prompts)

            for sent, output in zip(batch_sentences, outputs):
                score, reasoning = self._parse_model_output(output)
                result.append(
                    ScoredSentence(
                        sentence_id=sent["id"],
                        text=sent["text"],
                        score=score,
                        explanation=reasoning if reasoning else None,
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
        """Add explanations to scored sentences that lack them.

        For sentences without an explanation, re-runs inference with an
        explicit request for reasoning.  Sentences that already have an
        explanation are left untouched.
        """
        missing = [
            (i, s) for i, s in enumerate(scored) if not s.explanation
        ]

        if not missing:
            return scored

        if self._model is None:
            self._load_model()

        batch_size = 8
        indices: list[int] = []
        to_explain: list[ScoredSentence] = []

        for orig_idx, s in missing:
            indices.append(orig_idx)
            to_explain.append(s)

        for i in range(0, len(to_explain), batch_size):
            batch = to_explain[i : i + batch_size]
            prompts = [
                self._format_scoring_prompt(s.text) for s in batch
            ]
            outputs = self._generate_batch(prompts)

            for s, output in zip(batch, outputs):
                _score, reasoning = self._parse_model_output(output)
                if reasoning:
                    s.explanation = reasoning
                else:
                    s.explanation = (
                        f"The model scored this sentence at {s.score:.2f}."
                    )

        return scored

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        """Return ``True`` if the backend has been initialised with training data.

        Note: the model may still need to be loaded (lazy loading via
        ``_load_model``), but training data has been prepared.
        """
        return self._is_trained

    # ------------------------------------------------------------------
    # Model loading (lazy)
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Load base model in 4-bit and merge LoRA adapters for inference.

        Lazy-loaded on the first call to ``score()`` to avoid OOM at init
        time.  Requires ``torch``, ``transformers``, ``peft``, and
        ``bitsandbytes`` to be installed.

        Raises
        ------
        BackendError
            If no LoRA adapter checkpoint is found (training has not been
            run), or if the required libraries are not installed.
        """
        # Find the latest adapter checkpoint.
        adapter_checkpoints = sorted(self._adapter_path.glob("checkpoint-*"))
        if not adapter_checkpoints:
            raise BackendError(
                "Model not trained.  Run training/train_lora.py first "
                f"(expected adapter checkpoints in {self._adapter_path})."
            )

        latest_checkpoint = adapter_checkpoints[-1]
        logger.info("Loading LoRA model from %s", latest_checkpoint)

        # Delayed imports — these libraries are heavy and GPU-only.
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
        from peft import PeftModel

        # ---- 4-bit quantisation config ----
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        # ---- Load base model ----
        logger.info("Loading base model %s in 4-bit...", self.base_model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

        # ---- Load tokenizer ----
        tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # ---- Load LoRA adapters ----
        model = PeftModel.from_pretrained(
            base_model,
            str(latest_checkpoint),
            device_map="auto",
        )
        model.eval()

        self._model = model
        self._tokenizer = tokenizer

        logger.info(
            "LoRA model loaded successfully (base: %s, adapter: %s).",
            self.base_model_name,
            latest_checkpoint.name,
        )

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def _format_scoring_prompt(self, text: str) -> str:
        """Format a single sentence into the scoring prompt.

        Uses the same system prompt as training for consistency.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": SCORING_USER_TEMPLATE.format(text=text)},
        ]

        # Apply chat template.
        if self._tokenizer is not None and hasattr(self._tokenizer, "apply_chat_template"):
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            # Fallback for tokenizers without chat_template support.
            return (
                f"{SYSTEM_PROMPT}\n\n"
                f"{SCORING_USER_TEMPLATE.format(text=text)}\n"
            )

    def _generate_batch(self, prompts: list[str]) -> list[str]:
        """Run batched inference on a list of formatted prompt strings.

        Parameters
        ----------
        prompts : list[str]
            Tokenized chat-template prompt strings.

        Returns
        -------
        list[str]
            Decoded model outputs, one per prompt.
        """
        import torch

        if self._tokenizer is None or self._model is None:
            raise BackendError("Model not loaded. Call _load_model() first.")

        tokenizer = self._tokenizer
        model = self._model

        # Tokenize the batch.
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        )

        # Move to the same device as the model.
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.3,       # low temperature for consistent scoring
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only the newly generated tokens.
        input_lengths = inputs["input_ids"].shape[1]
        generated = outputs[:, input_lengths:]

        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        return [d.strip() for d in decoded]

    # ------------------------------------------------------------------
    # Output parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_model_output(text: str) -> tuple[float, str]:
        """Extract score and reasoning from the model's text output.

        Expected format:
            "Score: 0.85 | Reasoning: Contains natural phrasing..."

        Parameters
        ----------
        text : str
            Raw model output text.

        Returns
        -------
        tuple[float, str]
            (score, reasoning).  Score defaults to 0.5 if unparseable;
            reasoning is empty string if not found.
        """
        # Extract score.
        score_match = re.search(r"Score:\s*([\d.]+)", text)
        if score_match:
            try:
                score = float(score_match.group(1))
                score = max(0.0, min(1.0, score))
            except ValueError:
                score = 0.5
        else:
            score = 0.5

        # Extract reasoning.
        reasoning_match = re.search(r"Reasoning:\s*(.+?)(?:\n|$)", text, re.DOTALL)
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()
        else:
            reasoning = ""

        return score, reasoning
