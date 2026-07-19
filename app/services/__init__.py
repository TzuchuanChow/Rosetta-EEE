# Services — lazy imports to avoid requiring all heavy dependencies at once.
# Import specific services directly where needed:
#   from app.services.subtitle_parser import SubtitleParser
#   from app.services.feature_extractor import FeatureExtractor
#   etc.

__all__ = [
    "SubtitleParser", "ParsedSentence", "ParseResult",
    "YouTubeImporter",
    "FeatureExtractor",
    "AudioExtractor",
    "TranslatorService",
    "ExportService",
]


def __getattr__(name: str):
    """Lazy import services only when accessed."""
    if name in ("SubtitleParser", "ParsedSentence", "ParseResult"):
        from app.services.subtitle_parser import SubtitleParser, ParsedSentence, ParseResult
        return locals()[name]
    if name == "YouTubeImporter":
        from app.services.youtube_importer import YouTubeImporter
        return YouTubeImporter
    if name == "FeatureExtractor":
        from app.services.feature_extractor import FeatureExtractor
        return FeatureExtractor
    if name == "AudioExtractor":
        from app.services.audio_extractor import AudioExtractor
        return AudioExtractor
    if name == "TranslatorService":
        from app.services.translator import TranslatorService
        return TranslatorService
    if name == "ExportService":
        from app.services.export_service import ExportService
        return ExportService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
