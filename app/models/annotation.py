"""SQLAlchemy models for annotations, criteria versions, backend comparisons, and batch runs."""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base

# Reason categories for annotation labels
REASON_CATEGORIES = ("vocabulary", "idiom", "pattern", "cultural", "other")


class BatchRun(Base):
    """A batch of scoring or evaluation work."""

    __tablename__ = "batch_runs"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    backend_name: Mapped[str | None] = mapped_column(
        String(50), nullable=True
    )
    annotation_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )

    # Relationships
    comparisons: Mapped[list["BackendComparison"]] = relationship(
        "BackendComparison", back_populates="batch", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return (
            f"<BatchRun(id={self.id!r}, "
            f"backend={self.backend_name!r}, "
            f"annotations={self.annotation_count})>"
        )


class Annotation(Base):
    """User annotation on a sentence indicating whether it is worth learning."""

    __tablename__ = "annotations"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    sentence_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sentences.id"), nullable=False
    )
    label: Mapped[bool] = mapped_column(
        Boolean, nullable=False
    )  # True = worth learning, False = not
    reason_category: Mapped[str | None] = mapped_column(
        String(20), nullable=True, default=None
    )  # vocabulary, idiom, pattern, cultural, other
    backend_used: Mapped[str | None] = mapped_column(
        String(50), nullable=True
    )  # which backend scored it
    backend_score: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )  # the score the backend gave
    annotated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )
    batch_id: Mapped[str | None] = mapped_column(
        String(36), nullable=True
    )  # FK to batch_runs.id
    notes: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )  # user's optional notes

    # Relationships
    sentence: Mapped["Sentence"] = relationship(
        "Sentence", back_populates="annotations"
    )

    def __repr__(self) -> str:
        return (
            f"<Annotation(id={self.id!r}, "
            f"label={self.label!r}, "
            f"sentence_id={self.sentence_id!r})>"
        )


class CriteriaVersion(Base):
    """A versioned set of scoring criteria for a backend."""

    __tablename__ = "criteria_versions"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    backend_name: Mapped[str] = mapped_column(String(50), nullable=False)
    criteria_json: Mapped[str] = mapped_column(
        Text, nullable=False
    )  # JSON string of scoring criteria
    rubric_text: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )  # Natural-language rubric describing user's criteria
    precision_at_10: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    recall: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    f1_score: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    accuracy: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    annotation_count: Mapped[int] = mapped_column(
        Integer, nullable=False
    )  # how many annotations this was based on
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )

    def __repr__(self) -> str:
        return (
            f"<CriteriaVersion(id={self.id!r}, "
            f"version={self.version_number!r}, "
            f"backend={self.backend_name!r}, "
            f"active={self.is_active!r})>"
        )


class BackendComparison(Base):
    """Normalized comparison of a backend score against user label for a batch."""

    __tablename__ = "backend_comparisons"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    sentence_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sentences.id"), nullable=False
    )
    batch_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("batch_runs.id"), nullable=False
    )
    backend_name: Mapped[str] = mapped_column(
        String(50), nullable=False
    )
    score: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    explanation: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    user_label: Mapped[bool | None] = mapped_column(
        Boolean, nullable=True
    )  # what the user actually marked
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )

    # Relationships
    sentence: Mapped["Sentence"] = relationship("Sentence")
    batch: Mapped["BatchRun"] = relationship(
        "BatchRun", back_populates="comparisons"
    )

    def __repr__(self) -> str:
        return (
            f"<BackendComparison(id={self.id!r}, "
            f"sentence_id={self.sentence_id!r}, "
            f"backend={self.backend_name!r}, "
            f"score={self.score})>"
        )