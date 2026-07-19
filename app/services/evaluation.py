"""Evaluation service for measuring backend scoring accuracy.

Seeds the database with synthetic annotations, runs stratified 80/20
evaluation, computes metrics per backend, and persists results to
criteria_versions.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.annotation import Annotation, BatchRun, CriteriaVersion
from app.models.sentence import Sentence, SourceFile

logger = logging.getLogger(__name__)


def _compute_metrics(
    labels: list[bool],
    scores: list[float],
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute accuracy, precision, recall, F1 from labels and scores."""
    if len(labels) == 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    predictions = [s >= threshold for s in scores]
    tp = sum(1 for p, l in zip(predictions, labels) if p and l)
    fp = sum(1 for p, l in zip(predictions, labels) if p and not l)
    fn = sum(1 for p, l in zip(predictions, labels) if not p and l)
    tn = sum(1 for p, l in zip(predictions, labels) if not p and not l)

    total = len(labels)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


async def seed_test_data(session: AsyncSession) -> int:
    """Seed the database with synthetic annotations if empty.

    Returns the number of annotations seeded.
    """
    # Check if annotations already exist
    result = await session.execute(select(Annotation).limit(1))
    if result.scalar() is not None:
        return 0  # Already seeded

    ann_path = Path("data/test_annotations.json")
    if not ann_path.exists():
        logger.warning("No test annotations found at %s", ann_path)
        return 0

    with open(ann_path) as f:
        data = json.load(f)

    annotations_data = data["annotations"]

    # Create a source file for test data
    source = SourceFile(
        id=str(uuid.uuid4()),
        filename="test_annotations.json",
        file_path="data/test_annotations.json",
        media_type="test",
        title="Test Data",
        language="en",
        sentence_count=0,
    )
    session.add(source)
    await session.flush()

    # Create sentences
    seen_sentences = {}
    count = 0
    for a in annotations_data:
        sid = a["sentence_id"]
        if sid not in seen_sentences:
            sent = Sentence(
                id=sid,
                source_file_id=source.id,
                text=a["text"],
                start_ms=a.get("start_ms", 0),
                end_ms=a.get("end_ms", 1000),
                duration_ms=1000,
                index=count,
                language="en",
            )
            session.add(sent)
            seen_sentences[sid] = sent
            count += 1
            source.sentence_count += 1

    await session.flush()

    # Create annotations
    for a in annotations_data:
        ann = Annotation(
            id=str(uuid.uuid4()),
            sentence_id=a["sentence_id"],
            label=a["label"],
        )
        session.add(ann)

    await session.commit()
    logger.info("Seeded %d annotations from test data", len(annotations_data))
    return len(annotations_data)


async def run_evaluation(
    session: AsyncSession,
    backend_name: str = "fewshot_llm",
) -> dict[str, Any]:
    """Run a full evaluation of a backend against held-out annotations.

    Performs stratified 80/20 split, trains backend on 80%, scores 20%,
    computes metrics, and persists results to criteria_versions.
    """
    from app.backends import get_backend

    # Seed test data if needed
    await seed_test_data(session)

    # Load all annotations with sentence text
    stmt = (
        select(Annotation, Sentence.text)
        .join(Sentence, Annotation.sentence_id == Sentence.id)
    )
    result = await session.execute(stmt)
    rows = result.fetchall()

    if not rows:
        return {"error": "No annotations available for evaluation"}

    # Extract labels, texts, and ids
    all_ids = []
    all_texts = []
    all_labels = []
    for ann, text in rows:
        all_ids.append(ann.sentence_id)
        all_texts.append(text)
        all_labels.append(ann.label)

    # Stratified 80/20 split
    train_ids, test_ids, train_texts, test_texts, train_labels, test_labels = (
        train_test_split(
            all_ids, all_texts, all_labels,
            test_size=0.2,
            stratify=all_labels,
            random_state=42,
        )
    )

    # Create batch run
    batch = BatchRun(
        id=str(uuid.uuid4()),
        backend_name=backend_name,
        annotation_count=len(all_labels),
    )
    session.add(batch)
    await session.flush()

    # Initialize backend with training data
    backend = get_backend(backend_name)
    train_annotations = [
        {
            "sentence_id": sid,
            "text": text,
            "label": label,
            "annotated_at": datetime.utcnow().isoformat(),
        }
        for sid, text, label in zip(train_ids, train_texts, train_labels)
    ]

    # Generate personal rubric from training annotations
    from app.services.rubric_generator import RubricGenerator
    rubric_gen = RubricGenerator()
    rubric_text = await rubric_gen.generate(train_annotations)

    await backend.initialize(train_annotations, rubric_text=rubric_text)

    # Score test set
    test_sentences = [
        {"id": sid, "text": text}
        for sid, text in zip(test_ids, test_texts)
    ]
    scored = await backend.score(test_sentences)

    # Build score map
    score_map = {s.sentence_id: s.score for s in scored}

    # Align test labels with scores
    aligned_scores = []
    aligned_labels = []
    for sid, text, label in zip(test_ids, test_texts, test_labels):
        if sid in score_map:
            aligned_scores.append(score_map[sid])
            aligned_labels.append(label)

    # Compute metrics
    metrics = _compute_metrics(aligned_labels, aligned_scores)

    # Persist to criteria_versions
    # Get next version number for this backend
    ver_stmt = (
        select(CriteriaVersion)
        .where(CriteriaVersion.backend_name == backend_name)
        .order_by(CriteriaVersion.version_number.desc())
        .limit(1)
    )
    ver_result = await session.execute(ver_stmt)
    last_version = ver_result.scalar()
    next_version = (last_version.version_number + 1) if last_version else 1

    cv = CriteriaVersion(
        id=str(uuid.uuid4()),
        version_number=next_version,
        backend_name=backend_name,
        criteria_json=json.dumps({
            "train_size": len(train_labels),
            "test_size": len(test_labels),
            "model": getattr(backend, "_llm", None) and backend._llm.model or backend_name,
        }),
        rubric_text=rubric_text,
        accuracy=metrics["accuracy"],
        precision_at_10=metrics["precision"],
        recall=metrics["recall"],
        f1_score=metrics["f1"],
        annotation_count=len(all_labels),
        is_active=True,
    )
    session.add(cv)

    # Deactivate old versions
    old_stmt = (
        select(CriteriaVersion)
        .where(
            CriteriaVersion.backend_name == backend_name,
            CriteriaVersion.id != cv.id,
        )
    )
    old_result = await session.execute(old_stmt)
    for old in old_result.scalars().all():
        old.is_active = False

    await session.commit()

    return {
        "backend_name": backend_name,
        "version": next_version,
        "train_size": len(train_labels),
        "test_size": len(test_labels),
        "metrics": metrics,
        "batch_id": batch.id,
    }