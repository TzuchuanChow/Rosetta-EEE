"""SQLAlchemy models for sentences, source files, translations, and extracted audio."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


class SourceFile(Base):
    """A source media file from which sentences are extracted."""

    __tablename__ = "source_files"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1000), nullable=False)
    media_type: Mapped[str] = mapped_column(
        String(50), nullable=False
    )  # e.g. "movie", "tv_show", "game", "lyrics", "podcast"
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    language: Mapped[str] = mapped_column(
        String(10), nullable=False, default="en"
    )
    episode_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    season_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )
    sentence_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )

    # Relationships
    sentences: Mapped[list["Sentence"]] = relationship(
        "Sentence", back_populates="source_file", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<SourceFile(id={self.id!r}, filename={self.filename!r})>"


class Sentence(Base):
    """An individual sentence / subtitle line extracted from a source file."""

    __tablename__ = "sentences"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    source_file_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("source_files.id"), nullable=False
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    clean_text: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )  # noise-filtered version
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_ms: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )  # computed: end_ms - start_ms
    index: Mapped[int] = mapped_column(
        Integer, nullable=False
    )  # position in the original file
    language: Mapped[str] = mapped_column(
        String(10), nullable=False, default="en"
    )
    metadata_json: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )  # JSON string for extra info like character name
    cefr_level: Mapped[str | None] = mapped_column(
        String(4), nullable=True, default=None
    )  # CEFR difficulty level: A1, A2, B1, B2, C1, C2
    duplicate_of: Mapped[str | None] = mapped_column(
        String(36), nullable=True
    )  # sentence_id this is a near-duplicate of
    is_filtered: Mapped[bool] = mapped_column(
        default=False
    )  # True if filtered out during pre-processing
    embedding_json: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )  # JSON-serialized embedding vector for near-duplicate detection
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )

    # Relationships
    source_file: Mapped["SourceFile"] = relationship(
        "SourceFile", back_populates="sentences"
    )
    annotations: Mapped[list["Annotation"]] = relationship(
        "Annotation", back_populates="sentence", cascade="all, delete-orphan"
    )
    translations: Mapped[list["Translation"]] = relationship(
        "Translation", back_populates="sentence", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return (
            f"<Sentence(id={self.id!r}, index={self.index!r}, "
            f"text={self.text[:50]!r}..., cefr={self.cefr_level!r})>"
        )


class Translation(Base):
    """A translation of a sentence into another language."""

    __tablename__ = "translations"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    sentence_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sentences.id"), nullable=False
    )
    language: Mapped[str] = mapped_column(String(10), nullable=False)
    translated_text: Mapped[str] = mapped_column(Text, nullable=False)
    translator_model: Mapped[str | None] = mapped_column(
        String(100), nullable=True
    )  # e.g. "claude-sonnet-4-6"
    tts_audio_path: Mapped[str | None] = mapped_column(
        String(1000), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )

    # Relationships
    sentence: Mapped["Sentence"] = relationship(
        "Sentence", back_populates="translations"
    )

    def __repr__(self) -> str:
        return (
            f"<Translation(id={self.id!r}, "
            f"language={self.language!r}, "
            f"sentence_id={self.sentence_id!r})>"
        )


class ExtractedAudio(Base):
    """An audio clip extracted for a specific sentence."""

    __tablename__ = "extracted_audio"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    sentence_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sentences.id"),
        nullable=False,
        unique=True,
    )
    audio_path: Mapped[str] = mapped_column(String(1000), nullable=False)
    source_path: Mapped[str | None] = mapped_column(
        String(1000), nullable=True
    )  # original source file path
    extracted_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )

    # Relationships
    sentence: Mapped["Sentence"] = relationship("Sentence")

    def __repr__(self) -> str:
        return (
            f"<ExtractedAudio(id={self.id!r}, "
            f"sentence_id={self.sentence_id!r}, "
            f"audio_path={self.audio_path!r})>"
        )


class ContextSummary(Base):
    """A scene/situation summary for a sentence, with surrounding context lines.

    Generated by an LLM to provide learners with narrative context for
    understanding *why* a particular line is worth learning and how it fits
    into the scene.
    """

    __tablename__ = "context_summaries"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    sentence_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sentences.id"),
        nullable=False,
        unique=True,
    )
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    context_before: Mapped[str | None] = mapped_column(
        Text, nullable=True,
        comment="JSON array of preceding sentence texts",
    )
    context_after: Mapped[str | None] = mapped_column(
        Text, nullable=True,
        comment="JSON array of following sentence texts",
    )
    generated_by: Mapped[str | None] = mapped_column(
        String(100), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )

    # Relationships
    sentence: Mapped["Sentence"] = relationship("Sentence")

    def __repr__(self) -> str:
        return (
            f"<ContextSummary(id={self.id!r}, "
            f"sentence_id={self.sentence_id!r})>"
        )
