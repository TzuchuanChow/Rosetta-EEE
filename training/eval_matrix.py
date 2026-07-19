#!/usr/bin/env python3
"""
Matrix evaluation script — runs all pipeline combinations on a test set and
compares results with information-retrieval metrics (Precision@K, Recall@K,
NDCG, F1) plus latency and cost.

Usage:
    python training/eval_matrix.py --test-data data/test_annotations.json --output data/eval_results.csv
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class EvalResult:
    """Evaluation metrics for a single pipeline run."""

    pipeline_name: str
    precision_at_5: float = 0.0
    precision_at_10: float = 0.0
    precision_at_20: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    recall_at_20: float = 0.0
    ndcg: float = 0.0
    avg_score: float = 0.0
    avg_latency_ms: float = 0.0
    api_cost_usd: float = 0.0
    top_20_ids: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_test_data(path: str) -> tuple[list[dict], dict[str, bool]]:
    """Load test annotations JSON and split into sentences and labels.

    Expected JSON format — a list of objects, each containing at minimum
    ``id`` (or ``sentence_id``), ``text``, and ``label`` (truthy/falsy)::

        [
            {"id": "s1", "text": "How have you been?", "label": true},
            {"id": "s2", "text": "The cat sat on the mat.", "label": false},
            ...
        ]

    Parameters
    ----------
    path : str
        Path to the test annotations JSON file.

    Returns
    -------
    tuple[list[dict], dict[str, bool]]
        *sentences*: list of ``{"id": ..., "text": ...}`` dicts.
        *labels*: mapping from sentence ``id`` to boolean label.
    """
    data_path = Path(path).expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Test data file not found: {data_path}")

    with open(data_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)

    if not isinstance(raw, list):
        raise ValueError(
            f"Expected a JSON array of records, got {type(raw).__name__}"
        )

    sentences: list[dict] = []
    labels: dict[str, bool] = {}

    for idx, item in enumerate(raw):
        sid = item.get("id") or item.get("sentence_id")
        text = item.get("text")
        label = item.get("label")

        if sid is None or text is None or label is None:
            raise ValueError(
                f"Record {idx} is missing required fields "
                f"(id/sentence_id, text, label): {item}"
            )

        sentences.append({"id": str(sid), "text": str(text)})
        labels[str(sid)] = bool(label)

    logger.info(
        "Loaded %d test sentences (%d positive, %d negative).",
        len(sentences),
        sum(1 for v in labels.values() if v),
        sum(1 for v in labels.values() if not v),
    )

    return sentences, labels


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _compute_precision_at_k(
    ranked_ids: list[str],
    labels: dict[str, bool],
    k: int,
) -> float:
    """Precision@K: fraction of top-K that are relevant."""
    top_k = ranked_ids[:k]
    if not top_k:
        return 0.0
    return sum(1 for sid in top_k if labels.get(sid, False)) / len(top_k)


def _compute_recall_at_k(
    ranked_ids: list[str],
    labels: dict[str, bool],
    k: int,
) -> float:
    """Recall@K: fraction of all relevant items captured in top-K."""
    total_positives = sum(1 for v in labels.values() if v)
    if total_positives == 0:
        return 0.0
    top_k = ranked_ids[:k]
    relevant_found = sum(1 for sid in top_k if labels.get(sid, False))
    return relevant_found / total_positives


def _compute_ndcg(
    ranked_ids: list[str],
    labels: dict[str, bool],
    k: int | None = None,
) -> float:
    """Normalized Discounted Cumulative Gain.

    Uses binary relevance (0/1).  Truncates to *k* if provided, otherwise
    uses the full list.

    DCG = sum_{i=1}^{n} (2^{rel_i} - 1) / log2(i + 1)
    IDCG = ideal DCG (all relevant items first).
    NDCG = DCG / IDCG.
    """
    n = len(ranked_ids) if k is None else min(k, len(ranked_ids))
    if n == 0:
        return 0.0

    # Relevance as binary: 1 for positive, 0 for negative.
    rel = [1.0 if labels.get(sid, False) else 0.0 for sid in ranked_ids[:n]]

    # DCG
    dcg = 0.0
    for i, r in enumerate(rel):
        dcg += (2.0 ** r - 1.0) / math.log2(i + 2.0)  # i+2 because 1-indexed

    # IDCG: sort relevances descending
    ideal_rel = sorted(rel, reverse=True)
    idcg = 0.0
    for i, r in enumerate(ideal_rel):
        idcg += (2.0 ** r - 1.0) / math.log2(i + 2.0)

    if idcg == 0.0:
        return 0.0

    return dcg / idcg


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


async def evaluate_pipeline(
    runner,
    pipeline_name: str,
    sentences: list[dict],
    labels: dict[str, bool],
    k_values: list[int],
) -> EvalResult | None:
    """Run a single pipeline on the test set and compute all metrics.

    Parameters
    ----------
    runner : PipelineRunner
        An initialized pipeline runner with registered backends and pipelines.
    pipeline_name : str
        Name of the pipeline to evaluate.
    sentences : list[dict]
        Test sentences (each with ``id`` and ``text``).
    labels : dict[str, bool]
        Ground-truth labels keyed by sentence id.
    k_values : list[int]
        K values for Precision@K and Recall@K (e.g. ``[5, 10, 20]``).

    Returns
    -------
    EvalResult or None
        ``None`` if the pipeline raised an exception.
    """
    t_start = time.monotonic()

    try:
        result = await runner.run(pipeline_name, sentences)
    except Exception as exc:
        logger.warning("Pipeline '%s' failed: %s", pipeline_name, exc)
        return None

    elapsed_ms = (time.monotonic() - t_start) * 1000.0

    # Build ranked id list (sorted by score descending — PipelineResult is
    # already sorted, but we re-sort defensively).
    scored = sorted(result.sentences, key=lambda s: s.score, reverse=True)
    ranked_ids = [s.sentence_id for s in scored]

    # Compute metrics for each K
    eval_result = EvalResult(
        pipeline_name=pipeline_name,
        top_20_ids=ranked_ids[:20],
        avg_score=(
            sum(s.score for s in scored) / len(scored) if scored else 0.0
        ),
        avg_latency_ms=elapsed_ms,
        api_cost_usd=result.metadata.get("api_cost_usd", 0.0),
    )

    for k in k_values:
        p = _compute_precision_at_k(ranked_ids, labels, k)
        r = _compute_recall_at_k(ranked_ids, labels, k)

        setattr(eval_result, f"precision_at_{k}", round(p, 6))
        setattr(eval_result, f"recall_at_{k}", round(r, 6))

    eval_result.ndcg = round(_compute_ndcg(ranked_ids, labels), 6)

    return eval_result


async def evaluate_all(
    test_data_path: str,
    backends_filter: list[str] | None = None,
    k_values: list[int] | None = None,
) -> list[EvalResult]:
    """Load test data, run all pipelines, and return sorted evaluation results.

    Parameters
    ----------
    test_data_path : str
        Path to test annotations JSON.
    backends_filter : list[str] or None
        If provided, only pipelines whose names contain any of these backend
        substrings are included.  ``None`` means include all.
    k_values : list[int] or None
        K thresholds. Defaults to ``[5, 10, 20]``.

    Returns
    -------
    list[EvalResult]
        Sorted by NDCG descending (best first).
    """
    if k_values is None:
        k_values = [5, 10, 20]

    # Lazy imports so the script is importable even without app installed.
    try:
        from app.backends.pipeline import PipelineRunner, create_default_pipelines
        from app.backends import BACKEND_REGISTRY, get_backend
    except ImportError as exc:
        logger.error(
            "Failed to import app backends. Ensure the project root is on "
            "PYTHONPATH (e.g. export PYTHONPATH=.). Error: %s",
            exc,
        )
        raise

    # -- Load data -----------------------------------------------------------
    sentences, labels = load_test_data(test_data_path)

    # -- Create runner and register backends ---------------------------------
    runner = PipelineRunner()

    for name, backend_cls in BACKEND_REGISTRY.items():
        if backends_filter and name not in backends_filter:
            logger.info("Skipping backend '%s' (not in --backends filter).", name)
            continue
        try:
            backend = backend_cls()
            runner.register(backend)
        except Exception as exc:
            logger.warning(
                "Could not initialize backend '%s': %s. Skipping.", name, exc
            )

    create_default_pipelines(runner)

    pipeline_names = runner.list_pipelines()

    # Apply backend filter to pipeline names as well
    if backends_filter:
        pipeline_names = [
            p for p in pipeline_names
            if any(b in p for b in backends_filter)
        ]

    logger.info("Evaluating %d pipelines on %d sentences...",
                 len(pipeline_names), len(sentences))

    # -- Run all pipelines ---------------------------------------------------
    results: list[EvalResult] = []

    for name in pipeline_names:
        logger.info("Running pipeline: %s", name)
        er = await evaluate_pipeline(runner, name, sentences, labels, k_values)
        if er is not None:
            results.append(er)

    # Sort by NDCG descending
    results.sort(key=lambda r: r.ndcg, reverse=True)

    return results


# ---------------------------------------------------------------------------
# Inter-backend agreement & disagreement analysis
# ---------------------------------------------------------------------------


def compute_agreement(results: list[EvalResult]) -> list[dict]:
    """Compute pairwise top-20 overlap between pipelines.

    Returns a list of rows suitable for CSV output, each containing
    ``pipeline_a``, ``pipeline_b``, and ``overlap_pct``.
    """
    rows: list[dict] = []
    for r_a, r_b in combinations(results, 2):
        set_a = set(r_a.top_20_ids)
        set_b = set(r_b.top_20_ids)
        intersection = set_a & set_b
        union = set_a | set_b
        overlap = (len(intersection) / len(union) * 100.0) if union else 0.0
        rows.append({
            "pipeline_a": r_a.pipeline_name,
            "pipeline_b": r_b.pipeline_name,
            "overlap_pct": round(overlap, 2),
        })
    return rows


def compute_disagreement(
    results: list[EvalResult],
    sentences: list[dict],
) -> list[dict]:
    """Find sentences where pipelines disagree most (highest score variance).

    For each sentence, compute the variance of scores across all pipelines.
    Return sentences sorted by variance descending, limited to the top 50.

    Returns a list of rows with ``sentence_id``, ``text``, ``score_variance``,
    and per-pipeline score columns.
    """
    if len(results) < 2:
        return []

    # Build sentence id -> text lookup
    text_lookup: dict[str, str] = {s["id"]: s["text"] for s in sentences}

    # Build per-sentence score maps across pipelines
    pipeline_names = [r.pipeline_name for r in results]
    sentence_scores: dict[str, dict[str, float]] = {}

    # We don't have per-sentence scores directly from EvalResult, so we
    # need to re-derive them.  The PipelineResult.sentences have what we need.
    # Since evaluate_all already ran all pipelines, we'd ideally cache those.
    # For simplicity, this function accepts the aggregated EvalResult list;
    # the caller should pass sentence-level data separately.
    #
    # For a more practical approach, we compute disagreement from the
    # top-20 overlap patterns: if two pipelines disagree on whether a
    # sentence is in the top 20, that is a disagreement signal.

    # Collect all sentence ids that appear in any pipeline's top 20
    all_candidate_ids: set[str] = set()
    for r in results:
        all_candidate_ids.update(r.top_20_ids)

    # For each such sentence, count how many pipelines included it in top 20
    rows: list[dict] = []
    for sid in sorted(all_candidate_ids):
        inclusion_count = sum(1 for r in results if sid in r.top_20_ids)
        inclusion_rate = inclusion_count / len(results)
        # Variance of a Bernoulli across pipelines: p * (1 - p)
        variance = inclusion_rate * (1.0 - inclusion_rate)

        row: dict = {
            "sentence_id": sid,
            "text": text_lookup.get(sid, ""),
            "pipeline_inclusion_count": inclusion_count,
            "total_pipelines": len(results),
            "inclusion_rate": round(inclusion_rate, 4),
            "disagreement_score": round(variance, 4),
        }
        # Per-pipeline boolean: is this sentence in top 20?
        for r in results:
            row[f"in_{r.pipeline_name}"] = sid in r.top_20_ids
        rows.append(row)

    # Sort by disagreement_score descending (higher variance = more disagreement)
    rows.sort(key=lambda r: r["disagreement_score"], reverse=True)

    return rows[:50]


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _format_table(results: list[EvalResult]) -> str:
    """Format evaluation results as a printable ASCII table.

    The best pipeline (by NDCG) is highlighted with a ``*`` prefix.
    """
    if not results:
        return "(no results)"

    # Determine which K columns to show from the first result
    k_cols: list[int] = []
    for attr in dir(results[0]):
        if attr.startswith("precision_at_"):
            k_cols.append(int(attr.split("_")[-1]))
    k_cols = sorted(set(k_cols))

    # Build headers
    headers = ["Pipeline"]
    for k in k_cols:
        headers.append(f"P@{k}")
    for k in k_cols:
        headers.append(f"R@{k}")
    headers += ["NDCG", "Lat(ms)", "Cost($)"]

    # Column widths
    col_widths = [max(len(h), 30) for h in headers]
    col_widths[0] = max(col_widths[0], max(len(r.pipeline_name) for r in results))

    def fmt_row(values: list[str], highlight: bool = False) -> str:
        line = ""
        for val, w in zip(values, col_widths):
            line += f"{val:>{w}}  "
        line = line.rstrip()
        if highlight:
            line = "\033[1;32m" + line + "\033[0m"
        return line

    separator = "-" * (sum(col_widths) + 2 * (len(col_widths) - 1))

    lines: list[str] = [
        separator,
        fmt_row(headers),
        separator,
    ]

    best_idx = 0  # results are sorted by NDCG descending

    for i, r in enumerate(results):
        vals = [r.pipeline_name]
        for k in k_cols:
            vals.append(f"{getattr(r, f'precision_at_{k}'):.4f}")
        for k in k_cols:
            vals.append(f"{getattr(r, f'recall_at_{k}'):.4f}")
        vals.append(f"{r.ndcg:.4f}")
        vals.append(f"{r.avg_latency_ms:.0f}")
        vals.append(f"{r.api_cost_usd:.4f}")
        lines.append(fmt_row(vals, highlight=(i == best_idx)))

    lines.append(separator)

    if results:
        best = results[best_idx]
        lines.append(
            f"Best pipeline: \033[1;32m{best.pipeline_name}\033[0m "
            f"(NDCG={best.ndcg:.4f})"
        )

    return "\n".join(lines)


def save_csv(results: list[EvalResult], output_path: str) -> None:
    """Save evaluation results to a CSV file.

    Tries to use ``pandas`` first; falls back to the stdlib ``csv`` module.
    """
    if not results:
        logger.warning("No results to save.")
        return

    # Determine K columns
    k_cols: list[int] = []
    for attr in dir(results[0]):
        if attr.startswith("precision_at_"):
            k_cols.append(int(attr.split("_")[-1]))
    k_cols = sorted(set(k_cols))

    fields = ["pipeline_name"]
    for k in k_cols:
        fields.append(f"precision@{k}")
    for k in k_cols:
        fields.append(f"recall@{k}")
    fields += ["ndcg", "avg_latency_ms", "api_cost_usd"]

    try:
        import pandas as pd

        rows: list[dict] = []
        for r in results:
            row: dict = {"pipeline_name": r.pipeline_name}
            for k in k_cols:
                row[f"precision@{k}"] = getattr(r, f"precision_at_{k}")
            for k in k_cols:
                row[f"recall@{k}"] = getattr(r, f"recall_at_{k}")
            row["ndcg"] = r.ndcg
            row["avg_latency_ms"] = r.avg_latency_ms
            row["api_cost_usd"] = r.api_cost_usd
            rows.append(row)

        df = pd.DataFrame(rows, columns=fields)
        df.to_csv(output_path, index=False)
        logger.info("Saved evaluation results to %s (pandas).", output_path)

    except ImportError:
        logger.debug("pandas not available, falling back to csv module.")
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for r in results:
                row: dict = {"pipeline_name": r.pipeline_name}
                for k in k_cols:
                    row[f"precision@{k}"] = getattr(r, f"precision_at_{k}")
                for k in k_cols:
                    row[f"recall@{k}"] = getattr(r, f"recall_at_{k}")
                row["ndcg"] = r.ndcg
                row["avg_latency_ms"] = r.avg_latency_ms
                row["api_cost_usd"] = r.api_cost_usd
                writer.writerow(row)

        logger.info("Saved evaluation results to %s (csv module).", output_path)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Matrix evaluation — run all pipeline combinations on a test set "
            "and compare results with IR metrics."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--test-data",
        type=str,
        required=True,
        dest="test_data",
        help="Path to test annotations JSON file (required).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./data/eval_results.csv",
        help="Output CSV path for evaluation results.",
    )
    parser.add_argument(
        "--backends",
        type=str,
        default=None,
        help=(
            "Comma-separated backend names to include "
            "(default: all available)."
        ),
    )
    parser.add_argument(
        "--k-values",
        type=str,
        default="5,10,20",
        dest="k_values",
        help="Comma-separated K values for Precision@K / Recall@K.",
    )

    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def async_main(args: argparse.Namespace) -> None:
    """Async entry point: evaluate, print, save."""
    # Parse K values
    try:
        k_values = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]
    except ValueError:
        logger.error("Invalid --k-values: %s", args.k_values)
        sys.exit(1)

    if not k_values:
        k_values = [5, 10, 20]

    # Parse backend filter
    backends_filter: list[str] | None = None
    if args.backends:
        backends_filter = [b.strip() for b in args.backends.split(",") if b.strip()]

    # Evaluate
    results = await evaluate_all(
        test_data_path=args.test_data,
        backends_filter=backends_filter,
        k_values=k_values,
    )

    if not results:
        print("No pipeline completed successfully. Check logs for details.")
        return

    # Print table
    print()
    print(_format_table(results))

    # Save main results CSV
    save_csv(results, args.output)

    # Compute and save agreement
    sentences, _labels = load_test_data(args.test_data)
    agreement_rows = compute_agreement(results)
    if agreement_rows:
        agreement_path = Path(args.output).with_suffix("").with_name(
            Path(args.output).stem + "_agreement.csv"
        )
        agreement_path = str(agreement_path)
        _save_csv_simple(agreement_rows, agreement_path)

    # Compute and save disagreement
    disagreement_rows = compute_disagreement(results, sentences)
    if disagreement_rows:
        disagreement_path = Path(args.output).with_suffix("").with_name(
            Path(args.output).stem + "_disagreement.csv"
        )
        disagreement_path = str(disagreement_path)
        _save_csv_simple(disagreement_rows, disagreement_path)


def _save_csv_simple(rows: list[dict], output_path: str) -> None:
    """Save a list of homogeneous dicts to CSV.

    Falls back to ``csv`` module if ``pandas`` is unavailable.
    """
    if not rows:
        return

    try:
        import pandas as pd
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)
        logger.info("Saved to %s (pandas).", output_path)
    except ImportError:
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        logger.info("Saved to %s (csv module).", output_path)


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    args = parse_args()
    logger.info("Arguments: %s", vars(args))

    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
