"""Subtitle parsing service using pysubs2.

Handles SRT, VTT, ASS, SSA formats. Extracts, filters, and merges subtitle
events into usable sentence-level data structures.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pysubs2

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ParsedSentence:
    """A single parsed subtitle event after noise filtering and merging."""

    text: str
    clean_text: str
    start_ms: int
    end_ms: int
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParseResult:
    """Result of parsing a subtitle file."""

    sentences: list[ParsedSentence]
    total_events: int
    filtered_count: int
    merged_count: int
    source_format: str
    sound_effect_count: int = 0
    exact_deduped: int = 0


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".srt", ".vtt", ".ass", ".ssa")

# Patterns that indicate a line should be entirely discarded.
_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bracket-wrapped content: [sound effects], [music], [applause], etc.
    # Lines that consist ONLY of bracket content (possibly across multiple
    # bracketed sections, with optional whitespace) are noise.
    re.compile(r"^\s*\[.*?\]\s*$"),
    # Lines that are only numbers and/or punctuation / symbols.
    re.compile(r"^[\d\s\W_]+$"),
    # Lines that are a single speaker label (possibly with V.O. qualifier)
    # like "JOHN:", "JOHN (V.O.):", "JOHN(V.O.):"
    re.compile(r"^[A-Z][A-Z\s]+(?:\(V\.?O\.?\))?\s*:\s*$"),
)

# Speaker label at the *start* of a line — strip it but keep the rest.
_SPEAKER_LABEL_RE: re.Pattern[str] = re.compile(
    r"^(?:[A-Z][A-Z\s]+(?:\(V\.?O\.?\))?\s*:\s*)+"
)

# Lyrics markers: ♪ or ♫ — strip the marker but keep the text.
_LYRICS_MARKER_RE: re.Pattern[str] = re.compile(r"^[♪♫]\s*")

# Sound-effect/laughter/caption brackets (case-insensitive)
_SOUND_EFFECT_RE: re.Pattern[str] = re.compile(
    r"""
    ^\s*
    [\[\(]
    \s*
    (?:
        laughter|applause|music|cheering|applause|song|caption|speaking\s+\w+
        |sighs|cough|coughing|screaming|shouting|laughing|chuckles|sighing
        |phone\s+rings|knocking|door\s+opens|door\s+closes|footsteps
        |engine|explosion|gunshot|alarm|bell|whistle|beep
        |in\s+\w+|over\s+\w+|on\s+\w+|off\s+\w+
    )
    \s*
    [\]\)]
    \s*$
""",
    re.IGNORECASE | re.VERBOSE,
)

# Sentence-ending punctuation that indicates a complete utterance.
_SENTENCE_END_RE: re.Pattern[str] = re.compile(r"[.!?:]$")


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def detect_format(file_path: str | Path) -> str:
    """Detect subtitle format from file extension.

    Args:
        file_path: Path to the subtitle file.

    Returns:
        The detected format string (e.g. "srt", "vtt", "ass", "ssa"), or
        "unknown" if the extension is not recognised.
    """
    ext = Path(file_path).suffix.lower()
    return ext.lstrip(".") if ext in SUPPORTED_EXTENSIONS else "unknown"


def supported_formats() -> list[str]:
    """Return the list of supported subtitle file extensions."""
    return list(SUPPORTED_EXTENSIONS)


# ---------------------------------------------------------------------------
# SubtitleParser
# ---------------------------------------------------------------------------


class SubtitleParser:
    """Parse subtitle files into structured sentence data.

    Handles SRT, VTT, ASS, and SSA formats via pysubs2.  Applies noise
    filtering and merges continuation lines into complete sentences.
    """

    def __init__(self) -> None:
        """Initialise the parser with noise patterns to filter."""
        self._noise_patterns: tuple[re.Pattern[str], ...] = _NOISE_PATTERNS

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_file(
        self,
        file_path: str | Path,
        source_info: dict[str, Any] | None = None,
    ) -> ParseResult:
        """Parse a subtitle file and return structured results.

        Args:
            file_path: Path to the subtitle file.
            source_info: Optional metadata dict attached to every parsed
                sentence's ``metadata`` field.

        Returns:
            A ``ParseResult`` containing the extracted sentences and
            processing statistics.
        """
        file_path = Path(file_path)
        source_info = source_info or {}

        subs = self._load_subs(file_path)
        fmt = detect_format(file_path)

        raw_events: list[dict[str, Any]] = []
        for event in subs.events:
            raw_events.append({
                "text": event.plaintext,
                "start_ms": event.start,
                "end_ms": event.end,
            })

        total_events = len(raw_events)

        # Step 0a — remove sound effects
        sound_effect_count = 0
        sound_filtered: list[dict[str, Any]] = []
        for evt in raw_events:
            if _SOUND_EFFECT_RE.match(evt["text"].strip()):
                sound_effect_count += 1
            else:
                sound_filtered.append(evt)

        # Step 0b — exact dedup within file
        deduped_events: list[dict[str, Any]] = []
        seen_texts: set[str] = set()
        exact_deduped = 0
        for evt in sound_filtered:
            text_lower = evt["text"].strip().lower()
            if text_lower and text_lower in seen_texts:
                exact_deduped += 1
            else:
                if text_lower:
                    seen_texts.add(text_lower)
                deduped_events.append(evt)

        # Step 1 — filter noise
        filtered_events: list[dict[str, Any]] = []
        filtered_count = 0
        for evt in deduped_events:
            cleaned = self._filter_noise(evt["text"])
            if cleaned is None:
                filtered_count += 1
                continue
            evt["clean_text"] = cleaned
            filtered_events.append(evt)

        # Step 2 — merge continuations
        merged_events = self._merge_continuations(filtered_events)
        merged_count = len(filtered_events) - len(merged_events)

        # Step 3 — build ParsedSentence list
        sentences: list[ParsedSentence] = []
        for idx, evt in enumerate(merged_events):
            metadata: dict[str, Any] = dict(source_info)
            metadata.setdefault("source_format", fmt)
            sentences.append(
                ParsedSentence(
                    text=evt["text"],
                    clean_text=evt["clean_text"],
                    start_ms=evt["start_ms"],
                    end_ms=evt["end_ms"],
                    index=idx,
                    metadata=metadata,
                )
            )

        logger.info(
            "Parsed %s: %d total, %d filtered, %d merged -> %d sentences",
            file_path.name,
            total_events,
            filtered_count,
            merged_count,
            len(sentences),
        )

        return ParseResult(
            sentences=sentences,
            total_events=total_events,
            filtered_count=filtered_count,
            merged_count=merged_count,
            source_format=fmt,
            sound_effect_count=sound_effect_count,
            exact_deduped=exact_deduped,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_subs(self, file_path: Path) -> pysubs2.SSAFile:
        """Load a subtitle file with automatic encoding fallback.

        Tries UTF-8 first, then falls back to latin-1 (ISO-8859-1) if a
        ``UnicodeDecodeError`` is raised.
        """
        try:
            return pysubs2.load(str(file_path), encoding="utf-8")
        except UnicodeDecodeError:
            logger.warning(
                "UTF-8 decode failed for %s, falling back to latin-1",
                file_path.name,
            )
            return pysubs2.load(str(file_path), encoding="latin-1")

    def _filter_noise(self, text: str) -> str | None:
        """Filter noise from a subtitle text line.

        Returns:
            * ``None`` if the line should be completely discarded.
            * The cleaned text string if it is usable.
        """
        if not text or not text.strip():
            return None

        stripped = text.strip()

        # Discard lines matching any noise pattern.
        for pattern in self._noise_patterns:
            if pattern.match(stripped):
                return None

        # Strip speaker labels at the start of the line.
        cleaned = _SPEAKER_LABEL_RE.sub("", stripped).strip()

        # Strip lyrics markers (♪ or ♫) but keep the rest of the text.
        cleaned = _LYRICS_MARKER_RE.sub("", cleaned).strip()

        # If after cleaning we have nothing useful, discard.
        if not cleaned:
            return None

        return cleaned

    def _merge_continuations(
        self, events: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Merge consecutive subtitle events that form a single sentence.

        Heuristic:
            * If a subtitle text does NOT end with sentence-ending
              punctuation (``.``, ``!``, ``?``, ``:``), it likely
              continues into the next event.
            * Do NOT merge across scene changes (gap > 2000 ms).

        Returns:
            A new list of merged event dicts (each with ``text``,
            ``clean_text``, ``start_ms``, ``end_ms``).
        """
        if not events:
            return []

        merged: list[dict[str, Any]] = []
        current = dict(events[0])  # shallow copy

        for next_evt in events[1:]:
            gap = next_evt["start_ms"] - current["end_ms"]

            # Merge if the current text does not end with sentence-ending
            # punctuation AND the gap is within the continuation threshold.
            current_clean = current.get("clean_text", current["text"])
            if (
                gap <= 2000
                and current_clean
                and not _SENTENCE_END_RE.search(current_clean)
            ):
                # Merge texts
                current["text"] = current["text"] + " " + next_evt["text"]
                current["clean_text"] = (
                    current["clean_text"] + " " + next_evt["clean_text"]
                )
                current["end_ms"] = next_evt["end_ms"]
            else:
                merged.append(current)
                current = dict(next_evt)  # shallow copy

        merged.append(current)
        return merged
