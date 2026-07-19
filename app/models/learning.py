"""SQLAlchemy models for learning progress tracking with SM-2 spaced repetition."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


class LearningRecord(Base):
    """Tracks a user's learning progress for a sentence using SM-2 algorithm.

    Fields follow the standard SM-2 spaced repetition model:
    - ``repetitions`` — number of consecutive correct recalls
    - ``ease_factor`` — SM-2 easiness factor (starts at 2.5, min 1.3)
    - ``interval_days`` — current interval between reviews
    - ``next_review`` — date when this item is due for review
    """

    __tablename__ = "learning_records"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    sentence_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sentences.id"), nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="new"
    )  # new, learning, reviewing, mastered
    repetitions: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    ease_factor: Mapped[float] = mapped_column(
        Float, nullable=False, default=2.5
    )
    interval_days: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    last_reviewed: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True
    )
    next_review: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True
    )
    review_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    correct_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    incorrect_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    notes: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    # Relationships
    sentence: Mapped["Sentence"] = relationship("Sentence")

    def __repr__(self) -> str:
        return (
            f"<LearningRecord(id={self.id!r}, "
            f"sentence_id={self.sentence_id!r}, "
            f"status={self.status!r}, "
            f"repetitions={self.repetitions})>"
        )
