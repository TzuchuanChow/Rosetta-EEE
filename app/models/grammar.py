"""SQLAlchemy model for grammar point annotations on sentences."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


class GrammarPoint(Base):
    """A grammar pattern identified in a sentence for learning purposes.

    Each grammar point links a sentence to a specific grammatical pattern
    (e.g. "third conditional", "relative clause", "passive voice") with
    a description and example usage.
    """

    __tablename__ = "grammar_points"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    sentence_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sentences.id"), nullable=False
    )
    pattern_name: Mapped[str] = mapped_column(
        String(200), nullable=False
    )  # e.g. "Third Conditional", "Passive Voice", "Relative Clause"
    description: Mapped[str] = mapped_column(
        Text, nullable=False
    )  # explanation of the grammar pattern in context
    example: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )  # another example of the same pattern
    cefr_level: Mapped[str | None] = mapped_column(
        String(4), nullable=True
    )  # CEFR level where this grammar is typically taught
    category: Mapped[str | None] = mapped_column(
        String(50), nullable=True
    )  # broad category: tense, clause, voice, mood, article, etc.
    source: Mapped[str | None] = mapped_column(
        String(50), nullable=True, default="llm"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )

    # Relationships
    sentence: Mapped["Sentence"] = relationship("Sentence")

    def __repr__(self) -> str:
        return (
            f"<GrammarPoint(id={self.id!r}, "
            f"pattern={self.pattern_name!r}, "
            f"category={self.category!r})>"
        )
