from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ScoredSentence:
    sentence_id: str
    text: str
    score: float  # 0.0 to 1.0
    explanation: str | None = None


class ScoringBackend(ABC):
    """Abstract interface for sentence scoring backends."""

    name: str  # Set by subclass

    @abstractmethod
    async def initialize(self, annotations: list[dict]) -> None:
        """
        Initialize/train the backend from user annotations.
        Each annotation dict has: sentence_id, text, label (bool), annotated_at
        """
        ...

    @abstractmethod
    async def score(
        self,
        sentences: list[dict],  # each dict: id, text
        n_to_score: int | None = None,  # if set, only return top N
    ) -> list[ScoredSentence]:
        """
        Score unannotated sentences. Returns sorted by score descending.
        """
        ...

    @abstractmethod
    def needs_retraining(self) -> bool:
        """Check if backend needs re-initialization."""
        ...

    @abstractmethod
    async def get_explanations(
        self,
        scored: list[ScoredSentence],
    ) -> list[ScoredSentence]:
        """Add explanations to scored sentences. Returns same list with explanations filled."""
        ...

    @property
    @abstractmethod
    def min_annotations(self) -> int:
        """Minimum annotations needed before this backend can be used."""
        ...

    @property
    @abstractmethod
    def is_ready(self) -> bool:
        """Whether the backend is initialized and ready to score."""
        ...


class BackendError(Exception):
    pass


class InsufficientDataError(BackendError):
    pass
