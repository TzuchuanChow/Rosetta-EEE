"""SQLAlchemy model for vocabulary items extracted from sentences."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


class VocabularyItem(Base):
    """A vocabulary word extracted from a sentence for dictionary lookup.

    Each word is linked to its source sentence with linguistic annotations
    (lemma, POS, definition) and a CEFR difficulty level.
    """

    __tablename__ = "vocabulary_items"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    sentence_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sentences.id"), nullable=False
    )
    word: Mapped[str] = mapped_column(
        String(200), nullable=False
    )  # original word form as it appears
    lemma: Mapped[str | None] = mapped_column(
        String(200), nullable=True
    )  # base form (e.g. "run" for "running")
    pos: Mapped[str | None] = mapped_column(
        String(20), nullable=True
    )  # part of speech: noun, verb, adj, adv, etc.
    definition: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )  # dictionary definition (Chinese or English)
    definition_lang: Mapped[str | None] = mapped_column(
        String(10), nullable=True, default="zh"
    )  # language of definition
    cefr_level: Mapped[str | None] = mapped_column(
        String(4), nullable=True
    )  # CEFR level: A1-C2
    frequency_rank: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )  # rough frequency ranking (1 = most common)
    is_phrase: Mapped[bool] = mapped_column(
        default=False
    )  # True if this is a multi-word expression
    source: Mapped[str | None] = mapped_column(
        String(50), nullable=True, default="llm"
    )  # how was this extracted: "llm", "spacy", "manual"
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )

    # Relationships
    sentence: Mapped["Sentence"] = relationship("Sentence")

    def __repr__(self) -> str:
        return (
            f"<VocabularyItem(id={self.id!r}, word={self.word!r}, "
            f"pos={self.pos!r}, cefr={self.cefr_level!r})>"
        )
