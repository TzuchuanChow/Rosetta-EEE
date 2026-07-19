"""Screenshot model — stores extracted video frame screenshots for sentences."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


class Screenshot(Base):
    """A video frame screenshot extracted at a sentence's timestamp."""

    __tablename__ = "screenshots"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    sentence_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("sentences.id"), nullable=False, index=True
    )
    file_path: Mapped[str] = mapped_column(String(1000), nullable=False)
    timestamp_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_type: Mapped[str] = mapped_column(
        String(20), nullable=False, default="midpoint"
    )  # "start", "midpoint", "end"
    source_video_path: Mapped[str | None] = mapped_column(
        String(1000), nullable=True
    )
    quality: Mapped[int] = mapped_column(Integer, default=2)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    file_size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )

    # Relationship
    sentence: Mapped["Sentence"] = relationship("Sentence")

    def __repr__(self) -> str:
        return (
            f"<Screenshot(id={self.id!r}, "
            f"sentence_id={self.sentence_id!r}, "
            f"type={self.frame_type!r})>"
        )
