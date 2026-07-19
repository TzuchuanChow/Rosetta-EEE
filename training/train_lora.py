#!/usr/bin/env python3
"""
Standalone training script for LoRA fine-tuning an LLM on sentence annotations.

Usage:
    python training/train_lora.py --data data/training_data.json --output data/models/lora_adapters

Requirements:
    torch, transformers, peft, trl, datasets, bitsandbytes, accelerate
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SYSTEM_PROMPT: str = (
    "You are an expert language teacher. Rate how worth learning this English "
    "sentence is for a language learner. Consider: natural phrasing, useful "
    "grammar patterns, idiomatic expressions, real-world applicability, and "
    "whether the sentence structure is worth practicing. Score from 0.0 (not "
    "worth learning at all) to 1.0 (definitely worth learning). Then briefly "
    "explain your reasoning.\n\n"
    "Output format:\n"
    "Score: X.XX\n"
    "Reasoning: [1-2 sentence explanation]"
)

DEFAULT_TARGET_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_training_data(data_path: str) -> dict[str, Dataset]:
    """Load and prepare training data from a JSON file.

    Expected JSON format:
        [
            {
                "text": "How have you been?",
                "label": 0.85,
                "explanation": "Common greeting, natural phrasing"
            },
            ...
        ]

    Args:
        data_path: Path to the training data JSON file.

    Returns:
        A dict with keys ``"train"`` and ``"validation"`` containing
        the respective HuggingFace Dataset objects.

    Raises:
        FileNotFoundError: If ``data_path`` does not exist.
        ValueError: If the JSON structure is invalid or missing required fields.
    """
    data_path = Path(data_path).expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Training data file not found: {data_path}")

    with open(data_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)

    if not isinstance(raw, list):
        raise ValueError(
            f"Expected a JSON array of records, got {type(raw).__name__}"
        )

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        text = item.get("text")
        label = item.get("label")

        if text is None or label is None:
            raise ValueError(
                f"Record {idx} is missing required fields 'text' or 'label': {item}"
            )

        score: str = f"{float(label):.2f}"
        reasoning: str = item.get("explanation", "").strip() or "No explanation provided."

        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Sentence: {text}"},
            {"role": "assistant", "content": f"Score: {score} | Reasoning: {reasoning}"},
        ]

        records.append({"messages": messages, "text": text, "label": float(label)})

    dataset = Dataset.from_list(records)
    split = dataset.train_test_split(test_size=0.2, seed=42)

    logger.info(
        "Loaded %d total records — train: %d, validation: %d",
        len(records),
        len(split["train"]),
        len(split["test"]),
    )

    return {"train": split["train"], "validation": split["test"]}


# ---------------------------------------------------------------------------
# Helper: formatting function for chat template
# ---------------------------------------------------------------------------

def _format_chat(example: dict[str, Any], tokenizer: AutoTokenizer) -> dict[str, Any]:
    """Apply the tokenizer's chat template to a single example."""
    return {
        "text": tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    train_dataset: Dataset,
    val_dataset: Dataset,
    base_model: str,
    output_dir: str,
    epochs: int = 3,
    lr: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    batch_size: int = 4,
    gradient_accumulation: int = 4,
    use_4bit: bool = True,
) -> str:
    """Run LoRA fine-tuning on the provided datasets.

    Args:
        train_dataset: Training split.
        val_dataset: Validation split.
        base_model: HuggingFace model identifier (e.g. ``"mistralai/Mistral-7B-Instruct-v0.3"``).
        output_dir: Directory to save LoRA adapter weights.
        epochs: Number of training epochs.
        lr: Peak learning rate.
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha scaling factor.
        batch_size: Per-device training batch size.
        gradient_accumulation: Number of gradient accumulation steps.
        use_4bit: Whether to load the base model in 4-bit (QLoRA).

    Returns:
        The absolute path to the saved LoRA adapter directory.

    Raises:
        RuntimeError: If CUDA OOM is encountered, with a helpful suggestion.
    """
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    logger.info("Loading tokenizer for %s ...", base_model)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # ------------------------------------------------------------------
    # Quantization config (QLoRA)
    # ------------------------------------------------------------------
    bnb_config = None
    if use_4bit:
        logger.info("Using 4-bit quantization (QLoRA).")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    # ------------------------------------------------------------------
    # Base model
    # ------------------------------------------------------------------
    logger.info("Loading base model %s ...", base_model)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
    except torch.cuda.OutOfMemoryError:
        logger.error(
            "CUDA out-of-memory while loading the base model. "
            "Try reducing batch_size, enabling --use_4bit, or using a "
            "smaller base model."
        )
        sys.exit(1)

    # Enable gradient checkpointing to save memory
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # ------------------------------------------------------------------
    # LoRA configuration
    # ------------------------------------------------------------------
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=DEFAULT_TARGET_MODULES,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ------------------------------------------------------------------
    # Format datasets with chat template
    # ------------------------------------------------------------------
    logger.info("Applying chat template to datasets ...")
    train_dataset = train_dataset.map(
        lambda ex: _format_chat(ex, tokenizer),
        remove_columns=train_dataset.column_names,
    )
    val_dataset = val_dataset.map(
        lambda ex: _format_chat(ex, tokenizer),
        remove_columns=val_dataset.column_names,
    )

    # ------------------------------------------------------------------
    # Training arguments
    # ------------------------------------------------------------------
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        num_train_epochs=epochs,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,
        gradient_checkpointing=True,
        dataloader_num_workers=2,
        report_to="none",
        group_by_length=False,
        seed=42,
    )

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        max_seq_length=2048,
        dataset_text_field="text",
        packing=False,
    )

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    logger.info("Starting training (epochs=%d, lr=%g, lora_r=%d) ...", epochs, lr, lora_r)
    try:
        trainer.train()
    except torch.cuda.OutOfMemoryError:
        logger.error(
            "CUDA out-of-memory during training. "
            "Try reducing batch_size, increasing gradient_accumulation, "
            "or using a smaller max_seq_length."
        )
        sys.exit(1)

    # ------------------------------------------------------------------
    # Evaluate & save
    # ------------------------------------------------------------------
    logger.info("Running final evaluation ...")
    eval_results = trainer.evaluate()
    logger.info("Evaluation results: %s", json.dumps(eval_results, indent=2))

    adapter_path = output_dir / "adapter"
    logger.info("Saving LoRA adapter to %s ...", adapter_path)
    trainer.model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))

    logger.info("Training complete. Adapter saved to: %s", adapter_path)
    return str(adapter_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune an LLM on sentence annotations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to training data JSON file.",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="mistralai/Mistral-7B-Instruct-v0.3",
        help="HuggingFace base model identifier.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./data/models/lora_adapters",
        help="Output directory for LoRA adapter weights.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-4,
        help="Peak learning rate.",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=16,
        help="LoRA rank.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA alpha scaling factor.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Per-device training batch size.",
    )
    parser.add_argument(
        "--gradient_accumulation",
        type=int,
        default=4,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.2,
        help="Fraction of data to reserve for validation.",
    )
    parser.add_argument(
        "--use_4bit",
        type=lambda s: s.lower() not in ("false", "0", "no", "off"),
        default=True,
        help="Use 4-bit quantization (QLoRA). Pass --use_4bit=false to disable.",
    )

    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point: parse args, load data, train, report."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    args = parse_args()
    logger.info("Arguments: %s", vars(args))

    # -- Load data --
    datasets = load_training_data(args.data)

    # Override validation split if provided (already handled in load_training_data
    # with a default of 0.2).  Re-split if the user requested a different ratio.
    if abs(args.val_split - 0.2) > 1e-6:
        logger.info(
            "Re-splitting data with val_split=%.2f", args.val_split
        )
        # Build a single dataset from the original raw records
        with open(args.data, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        records = []
        for item in raw:
            text = item["text"]
            label = item.get("label", 0.0)
            score = f"{float(label):.2f}"
            reasoning = item.get("explanation", "").strip() or "No explanation provided."
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Sentence: {text}"},
                {"role": "assistant", "content": f"Score: {score} | Reasoning: {reasoning}"},
            ]
            records.append({"messages": messages, "text": text, "label": float(label)})
        full_dataset = Dataset.from_list(records)
        split = full_dataset.train_test_split(
            test_size=args.val_split, seed=42
        )
        train_ds = split["train"]
        val_ds = split["test"]
    else:
        train_ds = datasets["train"]
        val_ds = datasets["validation"]

    # -- Train --
    adapter_path = train(
        train_dataset=train_ds,
        val_dataset=val_ds,
        base_model=args.base_model,
        output_dir=args.output,
        epochs=args.epochs,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        use_4bit=args.use_4bit,
    )

    print(f"\nLoRA adapter saved to: {adapter_path}")


if __name__ == "__main__":
    main()
