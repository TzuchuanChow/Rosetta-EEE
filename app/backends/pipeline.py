"""
Pipeline system for chaining backends into multi-stage scoring pipelines.

A pipeline has up to 3 stages:
  Recall -> Rank -> Explain

Any backend can fill any role. The pipeline runner auto-discovers all combinations.

Pipeline names use "+" to indicate stage chaining. Example:
  "embed+lora" means embedding_rerank recall -> lora_llm rank
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from app.backends.base import BackendError, ScoredSentence, ScoringBackend
# NOTE: BACKEND_REGISTRY is imported lazily inside methods to avoid circular imports
# from app.backends import BACKEND_REGISTRY, get_backend

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """Configuration for a single scoring pipeline.

    Attributes
    ----------
    name : str
        Unique pipeline identifier (e.g. "embed+lora").
    recall_backend : str | None
        Backend name for the recall stage. ``None`` means no recall stage
        (all candidates flow through to the rank stage).
    rank_backend : str
        Backend name for the rank stage. Required.
    explain_backend : str | None
        Backend name for the explain stage. ``None`` means no explanations
        are generated (or the rank backend's own explanations are kept).
    recall_k : int
        How many candidates the recall stage returns to the rank stage.
        Default 200.
    """

    name: str
    recall_backend: str | None
    rank_backend: str
    explain_backend: str | None
    recall_k: int = 200


@dataclass
class PipelineResult:
    """Result of running a pipeline on a set of sentences.

    Attributes
    ----------
    pipeline_name : str
        The pipeline that produced this result.
    sentences : list[ScoredSentence]
        Scored sentences, sorted by score descending.
    metadata : dict
        Diagnostics including ``latency_ms``, ``api_cost_usd``,
        ``recall_count``, and ``stages_used``.
    """

    pipeline_name: str
    sentences: list[ScoredSentence]
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# PipelineRunner
# ---------------------------------------------------------------------------


class PipelineRunner:
    """Manages and executes multi-stage scoring pipelines.

    Backends are registered by name (strings matching ``BACKEND_REGISTRY``
    keys).  Once backends are registered, named :class:`PipelineConfig`
    instances can be created via :meth:`create` and then run via
    :meth:`run`.

    Typical usage::

        runner = PipelineRunner()
        runner.register(FewShotLLMBackend(api_key="..."))
        runner.register(EmbeddingRerankBackend(api_key="..."))
        create_default_pipelines(runner)

        result = await runner.run("embed+claude", sentences)
    """

    def __init__(self) -> None:
        self.backends: dict[str, ScoringBackend] = {}
        self._configs: dict[str, PipelineConfig] = {}

    # ----------------------------------------------------------------
    # Registration
    # ----------------------------------------------------------------

    def register(self, backend: ScoringBackend) -> None:
        """Add a backend instance to the runner.

        Parameters
        ----------
        backend : ScoringBackend
            An initialized backend instance. Its ``name`` attribute is used
            as the key.
        """
        self.backends[backend.name] = backend
        logger.info("Registered backend '%s' in pipeline runner.", backend.name)

    def create(self, config: PipelineConfig) -> None:
        """Register a named pipeline configuration.

        Parameters
        ----------
        config : PipelineConfig
            The pipeline definition.  All referenced backend names must
            already be registered via :meth:`register`.
        """
        # Validate that all referenced backends exist.
        if config.recall_backend is not None:
            if config.recall_backend not in self.backends:
                known = list(self.backends.keys())
                raise BackendError(
                    f"Pipeline '{config.name}' references unknown recall backend "
                    f"'{config.recall_backend}'. Registered backends: {known}"
                )

        if config.rank_backend not in self.backends:
            known = list(self.backends.keys())
            raise BackendError(
                f"Pipeline '{config.name}' references unknown rank backend "
                f"'{config.rank_backend}'. Registered backends: {known}"
            )

        if config.explain_backend is not None:
            if config.explain_backend not in self.backends:
                known = list(self.backends.keys())
                raise BackendError(
                    f"Pipeline '{config.name}' references unknown explain backend "
                    f"'{config.explain_backend}'. Registered backends: {known}"
                )

        self._configs[config.name] = config
        logger.info("Created pipeline '%s': %s -> %s -> %s.",
                     config.name,
                     config.recall_backend or "none",
                     config.rank_backend,
                     config.explain_backend or "none")

    # ----------------------------------------------------------------
    # Query
    # ----------------------------------------------------------------

    def list_pipelines(self) -> list[str]:
        """Return the names of all registered pipelines."""
        return sorted(self._configs.keys())

    def get_config(self, name: str) -> PipelineConfig:
        """Look up a pipeline configuration by name.

        Parameters
        ----------
        name : str
            Pipeline name.

        Returns
        -------
        PipelineConfig

        Raises
        ------
        BackendError
            If the pipeline name is not registered.
        """
        if name not in self._configs:
            known = list(self._configs.keys())
            raise BackendError(
                f"Unknown pipeline '{name}'. "
                f"Registered pipelines: {known}"
            )
        return self._configs[name]

    # ----------------------------------------------------------------
    # Execution
    # ----------------------------------------------------------------

    async def run(
        self,
        name: str,
        sentences: list[dict],
        n_results: int | None = None,
    ) -> PipelineResult:
        """Run a named pipeline on *sentences*.

        Execution proceeds in up to three stages:

        1. **Recall** (optional): The recall backend scores all sentences
           and the top ``recall_k`` are passed to the rank stage.  If
           ``recall_backend`` is ``None``, all sentences proceed directly
           to the rank stage.

        2. **Rank**: The rank backend scores the (possibly reduced) set
           of sentences and produces the final ordering.

        3. **Explain** (optional): If ``explain_backend`` is set, that
           backend adds explanations.  If it is ``None``, explanations
           from the rank backend are kept as-is.

        Parameters
        ----------
        name : str
            Name of a registered pipeline.
        sentences : list[dict]
            Each dict must have ``id`` and ``text`` keys.
        n_results : int | None
            When set, truncate the final result to this many sentences.

        Returns
        -------
        PipelineResult
        """
        config = self.get_config(name)
        t_start = time.monotonic()
        meta: dict[str, Any] = {
            "latency_ms": 0.0,
            "api_cost_usd": 0.0,
            "recall_count": len(sentences),
            "stages_used": [],
        }

        working_set = list(sentences)

        # ---- Stage 1: Recall ---------------------------------------------
        if config.recall_backend is not None:
            recall = self.backends[config.recall_backend]

            if not recall.is_ready:
                raise BackendError(
                    f"Recall backend '{recall.name}' is not initialized."
                )

            recall_results = await recall.score(
                sentences=working_set,
                n_to_score=config.recall_k,
            )

            # Rebuild the working set from recall results.
            recall_ids = {r.sentence_id for r in recall_results}
            working_set = [s for s in sentences if s["id"] in recall_ids]
            meta["recall_count"] = len(working_set)
            meta["stages_used"].append("recall")

            logger.info(
                "Pipeline '%s' recall stage: %d -> %d candidates.",
                name, len(sentences), len(working_set),
            )

        if not working_set:
            t_end = time.monotonic()
            meta["latency_ms"] = (t_end - t_start) * 1000.0
            return PipelineResult(
                pipeline_name=name,
                sentences=[],
                metadata=meta,
            )

        # ---- Stage 2: Rank -----------------------------------------------
        rank = self.backends[config.rank_backend]

        if not rank.is_ready:
            raise BackendError(
                f"Rank backend '{rank.name}' is not initialized."
            )

        scored = await rank.score(
            sentences=working_set,
            n_to_score=n_results,
        )
        meta["stages_used"].append("rank")

        logger.info(
            "Pipeline '%s' rank stage: scored %d sentences.",
            name, len(scored),
        )

        # ---- Stage 3: Explain --------------------------------------------
        if config.explain_backend is not None:
            explainer = self.backends[config.explain_backend]

            if not explainer.is_ready:
                raise BackendError(
                    f"Explain backend '{explainer.name}' is not initialized."
                )

            scored = await explainer.get_explanations(scored)
            meta["stages_used"].append("explain")

            logger.info(
                "Pipeline '%s' explain stage: added explanations via '%s'.",
                name, config.explain_backend,
            )

        t_end = time.monotonic()
        meta["latency_ms"] = (t_end - t_start) * 1000.0

        return PipelineResult(
            pipeline_name=name,
            sentences=scored,
            metadata=meta,
        )

    async def compare(
        self,
        pipeline_names: list[str],
        sentences: list[dict],
    ) -> dict[str, PipelineResult]:
        """Run multiple pipelines on the same input.

        Parameters
        ----------
        pipeline_names : list[str]
            Names of registered pipelines to run.
        sentences : list[dict]
            Each dict must have ``id`` and ``text`` keys.

        Returns
        -------
        dict[str, PipelineResult]
            Map from pipeline name to its result.
        """
        results: dict[str, PipelineResult] = {}

        for name in pipeline_names:
            results[name] = await self.run(name, sentences)

        return results

    async def matrix(
        self,
        sentences: list[dict],
        n_results: int = 20,
    ) -> list[dict]:
        """Run all registered pipelines and return tabular comparison data.

        This is useful for evaluating pipeline quality side-by-side.

        Parameters
        ----------
        sentences : list[dict]
            Each dict must have ``id`` and ``text`` keys.
        n_results : int
            Number of results per pipeline. Default 20.

        Returns
        -------
        list[dict]
            One entry per pipeline with summary fields:
            ``pipeline_name``, ``precision_k_hint``, ``avg_score``,
            ``latency_ms``, ``api_cost_usd``.
        """
        rows: list[dict] = []

        for name in self._configs:
            try:
                result = await self.run(name, sentences, n_results=n_results)
            except BackendError as exc:
                logger.warning(
                    "Pipeline '%s' failed: %s. Skipping in matrix.",
                    name, exc,
                )
                continue

            scores = [s.score for s in result.sentences]
            avg_score = sum(scores) / len(scores) if scores else 0.0

            rows.append({
                "pipeline_name": name,
                "precision_k_hint": len(result.sentences),
                "avg_score": round(avg_score, 4),
                "latency_ms": result.metadata.get("latency_ms", 0.0),
                "api_cost_usd": result.metadata.get("api_cost_usd", 0.0),
                "stages_used": result.metadata.get("stages_used", []),
            })

        # Sort by avg_score descending as a heuristic quality indicator.
        rows.sort(key=lambda r: r["avg_score"], reverse=True)

        logger.info(
            "Pipeline matrix complete: %d pipelines ran, %d passed.",
            len(self._configs), len(rows),
        )

        return rows

    async def auto_discover(
        self,
        sentences: list[dict],
        annotations: list[dict],
    ) -> str:
        """Run the matrix on test data and return the best pipeline name.

        The "best" pipeline is determined by running all registered
        pipelines and picking the one with the highest average score.
        This is a heuristic suitable for initial exploration; for
        rigorous evaluation use external metrics (MAP, NDCG, etc.).

        Parameters
        ----------
        sentences : list[dict]
            Each dict must have ``id`` and ``text`` keys.
        annotations : list[dict]
            Annotated data (not directly used by the heuristic — reserved
            for future metric computation).

        Returns
        -------
        str
            Name of the best-performing pipeline.

        Raises
        ------
        BackendError
            If no pipelines can be run successfully.
        """
        rows = await self.matrix(sentences)

        if not rows:
            raise BackendError(
                "auto_discover: no pipeline completed successfully. "
                "Ensure backends are initialized and have enough annotations."
            )

        best = rows[0]
        pipeline_name = best["pipeline_name"]
        logger.info(
            "auto_discover: selected '%s' (avg_score=%.4f, latency=%.0f ms).",
            pipeline_name, best["avg_score"], best["latency_ms"],
        )

        return pipeline_name


# ---------------------------------------------------------------------------
# Predefined pipeline factory
# ---------------------------------------------------------------------------


def create_default_pipelines(runner: PipelineRunner) -> None:
    """Register all standard pipeline combinations on *runner*.

    The predefined pipelines cover single-backend and multi-stage
    configurations.  All pipeline names follow the convention of
    joining stage abbreviations with ``+``:

    ======================= ================= =============== ================
    Pipeline                 Recall            Rank            Explain
    ======================= ================= =============== ================
    ``claude_only``          --                fewshot_llm     fewshot_llm
    ``embed+claude``         embedding_rerank  fewshot_llm     fewshot_llm
    ``claude+claude``        fewshot_llm       fewshot_llm     fewshot_llm
    ``embed+claude+explain`` embedding_rerank  fewshot_llm     fewshot_llm
    ``embed_only``           embedding_rerank  embedding_rerank --
    ``claude_only_direct``   --                fewshot_llm     --
    ======================= ================= =============== ================
    """
    combinations = [
        PipelineConfig("claude_only", None, "fewshot_llm", "fewshot_llm", 0),
        PipelineConfig("embed+claude", "embedding_rerank", "fewshot_llm", "fewshot_llm", 200),
        PipelineConfig("claude+claude", "fewshot_llm", "fewshot_llm", "fewshot_llm", 200),
        PipelineConfig("embed+claude+explain", "embedding_rerank", "fewshot_llm", "fewshot_llm", 200),
        PipelineConfig("embed_only", "embedding_rerank", "embedding_rerank", None, 200),
        PipelineConfig("claude_only_direct", None, "fewshot_llm", None, 0),
    ]

    for config in combinations:
        runner.create(config)

    logger.info(
        "Registered %d default pipeline combinations.",
        len(combinations),
    )
