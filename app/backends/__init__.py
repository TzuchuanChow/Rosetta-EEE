from app.backends.base import ScoringBackend, ScoredSentence, BackendError, InsufficientDataError
from app.backends.fewshot_llm import FewShotLLMBackend
from app.backends.embedding_rerank import EmbeddingRerankBackend
from app.backends.setfit_classifier import SetFitClassifierBackend
from app.backends.lora_llm import LoRALLMBackend

BACKEND_REGISTRY = {
    "fewshot_llm": FewShotLLMBackend,
    "embedding_rerank": EmbeddingRerankBackend,
    "setfit_classifier": SetFitClassifierBackend,
    "lora_llm": LoRALLMBackend,
}


def get_backend(name: str, **kwargs) -> ScoringBackend:
    """Factory function to create a backend by name."""
    if name not in BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown backend: {name}. Available: {list(BACKEND_REGISTRY.keys())}"
        )
    return BACKEND_REGISTRY[name](**kwargs)


def create_pipeline_runner(**backend_kwargs):
    """Create a PipelineRunner with all registered backends initialized.

    Pipeline imports are lazy to avoid circular imports.
    """
    from app.backends.pipeline import PipelineRunner, create_default_pipelines

    runner = PipelineRunner(backends={})
    for name, cls in BACKEND_REGISTRY.items():
        try:
            backend = cls(**backend_kwargs)
            runner.register(backend)
        except Exception:
            # Backend init can fail if a required dependency is missing
            # (e.g., no GPU for lora_llm, no setfit for setfit_classifier).
            # This is expected — the backend won't be registered, but the
            # runner still works with the remaining backends.
            pass
    create_default_pipelines(runner)
    return runner


__all__ = [
    "ScoringBackend",
    "ScoredSentence",
    "BackendError",
    "InsufficientDataError",
    "FewShotLLMBackend",
    "EmbeddingRerankBackend",
    "SetFitClassifierBackend",
    "LoRALLMBackend",
    "BACKEND_REGISTRY",
    "get_backend",
    "create_pipeline_runner",
]
