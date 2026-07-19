"""
Export service for generating CSV, JSON, and Anki decks from selected sentences.
"""

import csv
import json
import os
import random
from pathlib import Path
from typing import Any

import aiofiles
import genanki


class ExportService:
    """Service for exporting sentences to various formats."""

    def __init__(self):
        pass

    @staticmethod
    def _sanitize_filename(name: str) -> str:
        """Remove unsafe characters from filenames."""
        keep = (" ", ".", "_", "-")
        sanitized = "".join(c for c in name if c.isalnum() or c in keep)
        return sanitized.strip()

    async def export_csv(
        self,
        sentences: list[dict[str, Any]],
        output_path: str | Path,
        include_translations: bool = True,
    ) -> Path:
        """Write sentences to a CSV file.

        Args:
            sentences: List of sentence dicts with keys: text, source, score,
                       translations, start_ms, end_ms, id, annotations.
            output_path: Destination file path.
            include_translations: If True, add a column per translation language.

        Returns:
            The output path.
        """
        output_path = Path(output_path)

        # Collect all translation language keys across all sentences
        lang_columns: list[str] = []
        if include_translations:
            lang_set: set[str] = set()
            for s in sentences:
                translations = s.get("translations") or {}
                lang_set.update(translations.keys())
            lang_columns = sorted(lang_set)

        # Build header
        header = ["id", "text", "source_file", "start_ms", "end_ms", "score", "annotations"]
        if include_translations:
            header.extend(lang_columns)

        # Build rows
        rows: list[list[str]] = []
        for s in sentences:
            row = [
                str(s.get("id", "")),
                s.get("text", ""),
                s.get("source", s.get("source_file", "")),
                str(s.get("start_ms", "")),
                str(s.get("end_ms", "")),
                str(s.get("score", "")),
                json.dumps(s.get("annotations", []), ensure_ascii=False),
            ]
            if include_translations:
                translations = s.get("translations") or {}
                for lang in lang_columns:
                    row.append(translations.get(lang, ""))
            rows.append(row)

        async with aiofiles.open(output_path, "w", newline="", encoding="utf-8") as f:
            # Write header
            await f.write(",".join(self._quote_csv(v) for v in header) + "\n")
            # Write rows
            for row in rows:
                await f.write(",".join(self._quote_csv(v) for v in row) + "\n")

        return output_path

    @staticmethod
    def _quote_csv(value: str) -> str:
        """Quote a CSV field if needed."""
        val = value.replace('"', '""')
        if "," in val or '"' in val or "\n" in val:
            return f'"{val}"'
        return val

    async def export_json(
        self,
        sentences: list[dict[str, Any]],
        output_path: str | Path,
        include_translations: bool = True,
        include_audio_paths: bool = True,
    ) -> Path:
        """Write sentences to a pretty-printed JSON file.

        Args:
            sentences: List of sentence dicts.
            output_path: Destination file path.
            include_translations: If False, strip the translations key.
            include_audio_paths: If False, strip audio-related keys.

        Returns:
            The output path.
        """
        output_path = Path(output_path)

        output: list[dict[str, Any]] = []
        for s in sentences:
            entry = dict(s)
            if not include_translations:
                entry.pop("translations", None)
            if not include_audio_paths:
                for k in ("audio_path", "audio_file", "audio_clip"):
                    entry.pop(k, None)
            output.append(entry)

        content = json.dumps(output, ensure_ascii=False, indent=2)

        async with aiofiles.open(output_path, "w", encoding="utf-8") as f:
            await f.write(content)

        return output_path

    async def export_anki(
        self,
        sentences: list[dict[str, Any]],
        output_path: str | Path,
        deck_name: str = "English Learning",
        target_languages: list[str] | None = None,
    ) -> Path:
        """Create an Anki APKG deck from sentences.

        Each card:
          - Front: English sentence text
          - Back: Source info + translations (if available) + audio player (if audio exists)

        Args:
            sentences: List of sentence dicts.
            output_path: Destination .apkg file path.
            deck_name: Name of the Anki deck.
            target_languages: If set, only include translations for these languages.

        Returns:
            The output path.
        """
        output_path = Path(output_path)
        output_path = output_path.with_suffix(".apkg")

        # Create a unique model ID
        model_id = random.randint(1000000000, 9999999999)

        # Define the Anki model
        my_model = genanki.Model(
            model_id,
            "English Sentence Model",
            fields=[
                {"name": "Sentence"},
                {"name": "Source"},
                {"name": "Translations"},
                {"name": "Audio"},
            ],
            templates=[
                {
                    "name": "Card 1",
                    "qfmt": '<div class="sentence">{{Sentence}}</div>',
                    "afmt": (
                        '{{FrontSide}}'
                        '<hr id="answer">'
                        '<div class="source"><b>Source:</b> {{Source}}</div>'
                        '{{#Translations}}'
                        '<div class="translations"><b>Translations:</b><br>{{Translations}}</div>'
                        '{{/Translations}}'
                        '{{#Audio}}'
                        '<div class="audio">{{Audio}}</div>'
                        '{{/Audio}}'
                    ),
                }
            ],
            css=(
                ".card { font-family: Arial, sans-serif; font-size: 20px; text-align: center; "
                "color: black; background-color: white; padding: 20px; }"
                ".sentence { font-size: 28px; margin: 20px 0; }"
                ".source { font-size: 14px; color: #555; margin-top: 10px; }"
                ".translations { font-size: 16px; color: #333; margin-top: 10px; text-align: left; }"
                ".audio { margin-top: 10px; }"
            ),
        )

        deck = genanki.Deck(random.randint(1000000000, 9999999999), deck_name)

        # Collect media files
        package = genanki.Package(deck)
        existing_media: set[str] = set()

        for s in sentences:
            source_info = s.get("source", s.get("source_file", ""))
            if s.get("start_ms") is not None:
                source_info += f" [{s.get('start_ms')}ms"
                if s.get("end_ms") is not None:
                    source_info += f" - {s.get('end_ms')}ms"
                source_info += "]"

            # Translations
            translations_parts: list[str] = []
            raw_translations: dict[str, str] = s.get("translations") or {}
            for lang, text in raw_translations.items():
                if target_languages is not None and lang not in target_languages:
                    continue
                translations_parts.append(f"{lang}: {text}")
            translations_text = "<br>".join(translations_parts)

            # Audio
            audio_html = ""
            audio_path = s.get("audio_path") or s.get("audio_file") or s.get("audio_clip")
            if audio_path and os.path.isfile(audio_path):
                filename = os.path.basename(audio_path)
                # Ensure unique media filenames
                base, ext = os.path.splitext(filename)
                counter = 1
                while filename in existing_media:
                    filename = f"{base}_{counter}{ext}"
                    counter += 1
                existing_media.add(filename)

                package.media_files.append(str(audio_path))
                audio_html = f'<audio controls><source src="{filename}"></audio>'
            elif audio_path:
                # Path doesn't exist as a file — include a text note instead
                audio_html = f"[Audio: {audio_path}]"

            note = genanki.Note(
                model=my_model,
                fields=[
                    s.get("text", ""),
                    source_info,
                    translations_text,
                    audio_html,
                ],
            )
            deck.add_note(note)

        package.write_to_file(str(output_path))

        return output_path

    async def export_all(
        self,
        sentences: list[dict[str, Any]],
        output_dir: str | Path,
        formats: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Path]:
        """Export sentences to all requested formats.

        Args:
            sentences: List of sentence dicts.
            output_dir: Directory to write output files.
            formats: List of formats to export. Defaults to ["csv", "json", "anki"].
            **kwargs: Forwarded to individual export methods.

        Returns:
            Dict mapping format name to output path.
        """
        if formats is None:
            formats = ["csv", "json", "anki"]

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results: dict[str, Path] = {}

        for fmt in formats:
            fmt_lower = fmt.lower()
            sanitized = self._sanitize_filename(fmt_lower)
            out_path = output_dir / f"export.{sanitized}"

            if fmt_lower == "csv":
                include_translations = kwargs.get("include_translations", True)
                results["csv"] = await self.export_csv(
                    sentences, out_path.with_suffix(".csv"),
                    include_translations=include_translations,
                )
            elif fmt_lower == "json":
                include_translations = kwargs.get("include_translations", True)
                include_audio = kwargs.get("include_audio_paths", True)
                results["json"] = await self.export_json(
                    sentences, out_path.with_suffix(".json"),
                    include_translations=include_translations,
                    include_audio_paths=include_audio,
                )
            elif fmt_lower == "anki":
                deck_name = kwargs.get("deck_name", "English Learning")
                target_langs = kwargs.get("target_languages", None)
                results["anki"] = await self.export_anki(
                    sentences, out_path.with_suffix(".apkg"),
                    deck_name=deck_name,
                    target_languages=target_langs,
                )

        return results
