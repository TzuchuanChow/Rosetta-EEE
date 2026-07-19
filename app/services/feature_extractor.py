"""Feature extraction service for computing sentence embeddings and
structural NLP features.

Provides sentence embeddings via sentence-transformers, structural
linguistic features via spaCy, readability metrics via textstat, and
semantic similarity search via ChromaDB.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Iterator, TypeVar

import numpy as np

logger = logging.getLogger(__name__)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Standalone utility
# ---------------------------------------------------------------------------


def batch_iterable(iterable: list[T], batch_size: int) -> Iterator[list[T]]:
    """Yield successive batches of *batch_size* from *iterable*.

    Args:
        iterable: The list to split into batches.
        batch_size: Maximum number of items per batch.

    Yields:
        Sublists of length up to ``batch_size``.
    """
    for i in range(0, len(iterable), batch_size):
        yield iterable[i : i + batch_size]


# ---------------------------------------------------------------------------
# FeatureExtractor
# ---------------------------------------------------------------------------


class FeatureExtractor:
    """Compute sentence embeddings and structural NLP features.

    Models are loaded lazily on first use to avoid unnecessary memory
    consumption at import time.

    Parameters
    ----------
    embedding_model_name:
        Name of the sentence-transformers model to use.
        Defaults to ``settings.embedding_model`` (``"all-mpnet-base-v2"``).
    """

    def __init__(
        self,
        embedding_model_name: str | None = None,
    ) -> None:
        if embedding_model_name is None:
            from app.config import settings
            embedding_model_name = settings.embedding_model
        self._embedding_model_name = embedding_model_name
        self._embedding_model: Any = None
        self._spacy_nlp: Any = None
        self._chroma_client: Any = None

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _ensure_models(self) -> None:
        """Load sentence-transformers, spaCy, and ChromaDB if not already loaded.

        This method is called internally before any operation that
        requires one or more of these backends.  Each component is
        loaded once and cached for the lifetime of the instance.
        """
        # --- sentence-transformers ---
        if self._embedding_model is None:
            logger.info(
                "Loading sentence-transformers model: %s",
                self._embedding_model_name,
            )
            from sentence_transformers import SentenceTransformer

            self._embedding_model = SentenceTransformer(
                self._embedding_model_name
            )

        # --- spaCy ---
        if self._spacy_nlp is None:
            logger.info("Loading spaCy model: en_core_web_md")
            import spacy

            try:
                self._spacy_nlp = spacy.load("en_core_web_md")
            except OSError:
                logger.error(
                    "spaCy model 'en_core_web_md' not found. "
                    "Install it with: python -m spacy download en_core_web_md"
                )
                raise

        # --- ChromaDB ---
        if self._chroma_client is None:
            self._chroma_client = self._init_chromadb()

    @staticmethod
    def _init_chromadb() -> Any:
        """Initialise a ChromaDB client (embedded or HTTP server).

        Mode is controlled by :attr:`settings.chroma_mode`:

        * ``"embedded"`` — :class:`chromadb.PersistentClient` (local dev)
        * ``"server"``   — :class:`chromadb.HttpClient` (cloud / dedicated)

        Returns:
            A ChromaDB client instance, or ``None`` if the package is
            not available.
        """
        from app.config import settings

        try:
            import chromadb
        except ImportError:
            logger.warning(
                "ChromaDB is not installed. Vector-store features "
                "will be unavailable."
            )
            return None

        try:
            if settings.chroma_mode == "server":
                client = chromadb.HttpClient(
                    host=settings.chroma_host,
                    port=settings.chroma_port,
                )
                logger.info(
                    "ChromaDB HTTP client connected to %s:%d",
                    settings.chroma_host,
                    settings.chroma_port,
                )
            else:
                client = chromadb.PersistentClient(
                    path=settings.chroma_persist_dir,
                )
                logger.info(
                    "ChromaDB persistent client initialised at %s",
                    settings.chroma_persist_dir,
                )
            return client
        except Exception:
            logger.exception("Failed to initialise ChromaDB client")
            # ChromaDB init can fail if the server is unreachable or the
            # persist directory is unwritable. Return None gracefully;
            # vector store features will be unavailable.
            return None

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def compute_embeddings(self, sentences: list[str]) -> list[list[float]]:
        """Compute sentence embeddings for a list of sentences.

        Args:
            sentences: A list of sentence strings to embed.

        Returns:
            A list of embedding vectors, each represented as a list of
            floats.  The order matches ``sentences``.
        """
        self._ensure_models()

        embeddings: np.ndarray = self._embedding_model.encode(  # type: ignore[union-attr]
            sentences,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        # Convert to list-of-lists for JSON-serialisable output.
        return embeddings.tolist()

    def compute_centroid(self, embeddings: list[list[float]]) -> list[float]:
        """Compute the centroid (mean vector) of a set of embeddings.

        Args:
            embeddings: A list of embedding vectors.

        Returns:
            The mean vector as a list of floats.
        """
        arr = np.asarray(embeddings, dtype=np.float64)
        centroid = arr.mean(axis=0)
        return centroid.tolist()

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute the cosine similarity between two vectors.

        Args:
            a: First vector.
            b: Second vector.

        Returns:
            Cosine similarity in the range ``[-1, 1]``.
        """
        a_arr = np.asarray(a, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)

        norm_a = np.linalg.norm(a_arr)
        norm_b = np.linalg.norm(b_arr)

        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return float(np.dot(a_arr, b_arr) / (norm_a * norm_b))

    # ------------------------------------------------------------------
    # Structural NLP features
    # ------------------------------------------------------------------

    # POS tags associated with subordinating conjunctions / relative
    # pronouns — used as a rough clause-count approximation.
    _CLAUSE_POS: frozenset[str] = frozenset({"SCONJ", "WDT", "WP", "WP$", "WRB"})

    _DEPTH_CACHE: dict[int, int] = {}

    def compute_structural_features(self, sentence: str) -> dict[str, Any]:
        """Extract structural linguistic features from a single sentence.

        Uses spaCy for token-level analysis and textstat for readability
        scores.

        Args:
            sentence: The sentence text to analyse.

        Returns:
            A dictionary with the following keys:

            * ``sentence_length`` (int) — word count (tokens excluding
              punctuation).
            * ``avg_word_length`` (float) — average character count per
              word token.
            * ``dependency_depth`` (int) — maximum depth of the
              dependency parse tree.
            * ``clause_count`` (int) — approximate number of clauses
              based on subordinating conjunctions and relative pronouns.
            * ``pos_diversity`` (float) — ratio of unique POS tags to
              total tokens (range 0–1).
            * ``named_entity_count`` (int) — number of named entities
              detected.
            * ``has_passive_voice`` (bool) — ``True`` if a passive
              construction is detected.
            * ``has_conditional`` (bool) — ``True`` if a conditional
              word (if / whether / unless) is present.
            * ``has_question`` (bool) — ``True`` if the sentence ends
              with a question mark.
            * ``has_negation`` (bool) — ``True`` if a negation
              dependency or token is present.
            * ``flesch_reading_ease`` (float) — Flesch Reading Ease
              score.
            * ``flesch_kincaid_grade`` (float) — Flesch-Kincaid Grade
              Level.
        """
        self._ensure_models()
        doc = self._spacy_nlp(sentence)  # type: ignore[misc]

        return _extract_features_from_doc(doc, sentence)


    def compute_combined_features(self, sentences: list[str]) -> list[dict[str, Any]]:
        """Compute structural features for every sentence in a list.

        Args:
            sentences: List of sentence strings.

        Returns:
            A list of feature dicts (one per input sentence), each with
            the same schema as ``compute_structural_features``.
        """
        return [self.compute_structural_features(s) for s in sentences]

    # ------------------------------------------------------------------
    # Vector store (ChromaDB)
    # ------------------------------------------------------------------

    def build_vector_store(
        self,
        sentences: list[str],
        sentence_ids: list[str],
        collection_name: str = "sentences",
    ) -> Any:
        """Build or update a ChromaDB collection from a list of sentences.

        Args:
            sentences: The sentence texts.
            sentence_ids: Unique identifiers for each sentence (must
                match ``sentences`` in length and order).
            collection_name: Name of the ChromaDB collection to create
                or reuse.  Defaults to ``"sentences"``.

        Returns:
            The ChromaDB collection object, or ``None`` if ChromaDB is
            unavailable.
        """
        if self._chroma_client is None:
            logger.warning(
                "Cannot build vector store: ChromaDB client is not available."
            )
            return None

        if len(sentences) != len(sentence_ids):
            raise ValueError(
                f"Length mismatch: {len(sentences)} sentences vs "
                f"{len(sentence_ids)} sentence_ids"
            )

        self._ensure_models()

        embeddings = self.compute_embeddings(sentences)
        embedding_dim = len(embeddings[0]) if embeddings else 0

        collection = self._chroma_client.get_or_create_collection(
            name=collection_name,
        )

        # Check that stored vector dimensions match the configured model
        if collection.count() > 0:
            # Fetch one existing embedding to check dimensions
            existing = collection.get(limit=1, include=["embeddings"])
            if existing and existing.get("embeddings"):
                existing_dim = len(existing["embeddings"][0])
                if existing_dim != embedding_dim:
                    raise ValueError(
                        f"ChromaDB collection '{collection_name}' has {existing_dim}-dim vectors, "
                        f"but {self._embedding_model_name} produces {embedding_dim}-dim vectors. "
                        "This usually means the embedding model was changed after indexing. "
                        "Delete the chroma storage directory and re-index."
                    )

        collection.add(
            embeddings=embeddings,
            ids=sentence_ids,
            documents=sentences,
        )

        logger.info(
            "Added %d sentences to ChromaDB collection '%s'",
            len(sentences),
            collection_name,
        )
        return collection

    def query_similar(
        self,
        query_embedding: list[float],
        n_results: int = 200,
        collection_name: str = "sentences",
    ) -> list[dict[str, Any]]:
        """Query the vector store for sentences similar to a given embedding.

        Args:
            query_embedding: The query embedding vector.
            n_results: Maximum number of results to return (default
                200).
            collection_name: ChromaDB collection to query.

        Returns:
            A list of result dicts, each with keys ``id``, ``distance``,
            and ``metadata``.
        """
        if self._chroma_client is None:
            logger.warning(
                "Cannot query vector store: ChromaDB client is not available."
            )
            return []

        collection = self._chroma_client.get_or_create_collection(
            name=collection_name,
        )

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
        )

        # Normalise ChromaDB's output format into a flat list of dicts.
        output: list[dict[str, Any]] = []
        ids_list: list[list[str]] = results.get("ids", [[]])
        distances_list: list[list[float]] = results.get("distances", [[]])
        metadatas_list: list[list[dict[str, Any]]] = results.get(
            "metadatas", [[]]
        )

        for ids, dists, metas in zip(ids_list, distances_list, metadatas_list):
            for i, sid in enumerate(ids):
                entry: dict[str, Any] = {"id": sid, "distance": dists[i]}
                if metas and i < len(metas):
                    entry["metadata"] = metas[i] or {}
                else:
                    entry["metadata"] = {}
                output.append(entry)

        return output


# ---------------------------------------------------------------------------
# Internal feature extraction helpers
# ---------------------------------------------------------------------------

# Negation dependency labels recognised by spaCy's English models.
_NEGATION_DEPS: frozenset[str] = frozenset({"neg"})

# Passive-voice dependency labels (spaCy 3.x uses colon-separated forms).
_PASSIVE_NSUBJ: frozenset[str] = frozenset({"nsubjpass", "nsubj:pass"})
_PASSIVE_AUX: frozenset[str] = frozenset({"auxpass", "aux:pass"})

# Conditional trigger words (lowercased).
_CONDITIONAL_WORDS: frozenset[str] = frozenset({"if", "whether", "unless"})


def _extract_features_from_doc(doc: Any, sentence: str) -> dict[str, Any]:
    """Extract all structural features from a spaCy ``Doc``.

    Args:
        doc: A parsed spaCy ``Doc`` object.
        sentence: The original sentence string (used for textstat scores).

    Returns:
        A feature dictionary (see ``compute_structural_features``).
    """
    import textstat

    # Word-level tokens (exclude punctuation / whitespace).
    word_tokens = [
        t for t in doc if not t.is_punct and not t.is_space and t.text.strip()
    ]

    # --- sentence_length ---
    sentence_length = len(word_tokens)

    # --- avg_word_length ---
    total_chars = sum(len(t.text) for t in word_tokens)
    avg_word_length = (total_chars / sentence_length) if sentence_length > 0 else 0.0

    # --- dependency_depth ---
    dependency_depth = _max_dependency_depth(doc)

    # --- clause_count ---
    clause_count = sum(1 for t in doc if t.pos_ in FeatureExtractor._CLAUSE_POS)
    # Ensure at least one clause per sentence.
    if clause_count == 0:
        clause_count = 1

    # --- pos_diversity ---
    if sentence_length > 0:
        unique_pos = len({t.pos_ for t in word_tokens})
        pos_diversity = unique_pos / sentence_length
    else:
        pos_diversity = 0.0

    # --- named_entity_count ---
    named_entity_count = len(doc.ents)

    # --- has_passive_voice ---
    has_passive_voice = any(
        t.dep_ in _PASSIVE_NSUBJ or t.dep_ in _PASSIVE_AUX
        for t in doc
    )

    # --- has_conditional ---
    has_conditional = any(
        t.text.lower() in _CONDITIONAL_WORDS for t in doc
    )

    # --- has_question ---
    has_question = sentence.strip().endswith("?")

    # --- has_negation ---
    has_negation = any(t.dep_ in _NEGATION_DEPS for t in doc)

    # --- readability scores ---
    text = sentence.strip()
    flesch_reading_ease: float = textstat.flesch_reading_ease(text) if text else 0.0
    flesch_kincaid_grade: float = textstat.flesch_kincaid_grade(text) if text else 0.0

    return {
        "sentence_length": sentence_length,
        "avg_word_length": avg_word_length,
        "dependency_depth": dependency_depth,
        "clause_count": clause_count,
        "pos_diversity": pos_diversity,
        "named_entity_count": named_entity_count,
        "has_passive_voice": has_passive_voice,
        "has_conditional": has_conditional,
        "has_question": has_question,
        "has_negation": has_negation,
        "flesch_reading_ease": flesch_reading_ease,
        "flesch_kincaid_grade": flesch_kincaid_grade,
    }


def _max_dependency_depth(doc: Any) -> int:
    """Calculate the maximum depth of the dependency parse tree.

    Traverses from each token toward the root, counting edges.

    Args:
        doc: A spaCy ``Doc`` object.

    Returns:
        The maximum depth found, or 0 for an empty / single-token
        sentence.
    """
    max_depth = 0

    for token in doc:
        depth = 0
        current = token
        while current.head != current:  # root's head is itself
            depth += 1
            current = current.head
            # Safety cap for unusual parses.
            if depth > 200:
                break
        if depth > max_depth:
            max_depth = depth

    return max_depth
