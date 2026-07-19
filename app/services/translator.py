"""Translation and TTS service using any OpenAI-compatible LLM for idiomatic
translation and edge-tts for neural speech synthesis.

Provides asynchronous batch translation, per-language voice selection,
and a high-level ``generate_learning_card`` method that produces
translated text + audio for a given English sentence.

Configuration (via settings / .env):
    LLM_BASE_URL=https://api.deepseek.com/v1
    LLM_API_KEY=sk-xxx
    LLM_MODEL=deepseek-chat
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TTS voice mapping — neural voices via edge-tts
# ---------------------------------------------------------------------------

TTS_VOICES: dict[str, str] = {
    "fr": "fr-FR-HenriNeural",
    "es": "es-ES-AlvaroNeural",
    "de": "de-DE-ConradNeural",
    "ja": "ja-JP-KeitaNeural",
    "zh": "zh-CN-YunxiNeural",
    "it": "it-IT-DiegoNeural",
    "pt": "pt-BR-AntonioNeural",
    "ko": "ko-KR-InJoonNeural",
    "he": "he-IL-AvriNeural",        # Hebrew male
    "ar": "ar-SA-HamedNeural",       # Arabic male
    "ru": "ru-RU-DmitryNeural",      # Russian male
    "pl": "pl-PL-MarekNeural",       # Polish male
    "nl": "nl-NL-MaartenNeural",     # Dutch male
    "tr": "tr-TR-AhmetNeural",       # Turkish male
    "sv": "sv-SE-MattiasNeural",     # Swedish male
    "da": "da-DK-JeppeNeural",       # Danish male
    "fi": "fi-FI-HarriNeural",       # Finnish male
    "nb": "nb-NO-FinnNeural",        # Norwegian male
    "th": "th-TH-NiwatNeural",       # Thai male
    "vi": "vi-VN-NamMinhNeural",     # Vietnamese male
    "id": "id-ID-ArdiNeural",        # Indonesian male
    "ms": "ms-MY-OsmanNeural",       # Malay male
    "hi": "hi-IN-MadhurNeural",      # Hindi male
}

# Order-preserving language labels for LLM prompts
_LANG_LABELS: dict[str, str] = {
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "ja": "Japanese",
    "zh": "Chinese",
    "it": "Italian",
    "pt": "Portuguese",
    "ko": "Korean",
    "he": "Hebrew",
    "ar": "Arabic",
    "ru": "Russian",
    "pl": "Polish",
    "nl": "Dutch",
    "tr": "Turkish",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "nb": "Norwegian",
    "th": "Thai",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "ms": "Malay",
    "hi": "Hindi",
}

_SYSTEM_PROMPT: str = (
    "You are an expert translator. Translate the given text idiomatically — "
    "as a native speaker would naturally say or write it, NOT word-for-word "
    "or in a textbook style. Preserve the original register (casual, formal, "
    "slang), emotional tone, and overall naturalness. If the text contains a "
    "culturally-specific reference, find the closest natural equivalent in "
    "the target language. Output ONLY the translation, with no explanations, "
    "commentary, or quotation marks."
)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def get_voice(language: str) -> str:
    """Return the default neural voice for *language*, falling back to
    ``"en-US-GuyNeural"`` when the language code is not in the mapping."""
    return TTS_VOICES.get(language, "en-US-GuyNeural")


# ---------------------------------------------------------------------------
# TranslatorService
# ---------------------------------------------------------------------------


class TranslatorService:
    """Async service that translates text via any OpenAI-compatible LLM API
    and synthesises speech via edge-tts."""

    def __init__(self, api_key: str | None = None) -> None:
        """Initialise the translator.

        Args:
            api_key: LLM API key.  If ``None``, read from settings.
        """
        from app.services.llm_client import LLMClient

        self._llm = LLMClient(api_key=api_key)

    # ------------------------------------------------------------------
    # Translation
    # ------------------------------------------------------------------

    async def translate_idiomatic(
        self,
        text: str,
        source_lang: str = "en",
        target_lang: str = "fr",
        context: str | None = None,
    ) -> str:
        """Translate *text* idiomatically using the configured LLM.

        Args:
            text: The source text to translate.
            source_lang: Source language code (default ``"en"``).
            target_lang: Target language code (default ``"fr"``).
            context: Optional surrounding sentences for additional context.

        Returns:
            The translated text.
        """
        target_label = _LANG_LABELS.get(target_lang, target_lang)

        user_parts: list[str] = [
            f"Translate the following English text to {target_label}.",
        ]
        if context:
            user_parts.append(f"Context (surrounding text): {context}")
        user_parts.append(f'Text: "{text}"')

        user_message = "\n\n".join(user_parts)

        resp = await self._llm.chat(
            user_message=user_message,
            system_message=_SYSTEM_PROMPT,
            max_tokens=1024,
            temperature=0.3,
        )

        return resp.text.strip()

    async def translate_batch(
        self,
        sentences: list[str],
        target_langs: list[str],
        context: str | None = None,
    ) -> dict[str, list[str]]:
        """Translate a batch of sentences to multiple target languages.

        Args:
            sentences: List of source sentences (English).
            target_langs: Target language codes, e.g. ``["fr", "es", "de"]``.
            context: Optional shared context for all sentences.

        Returns:
            ``{lang_code: [translation_for_sentence_0, …], …}``
        """

        async def _translate_to_lang(lang: str) -> list[str]:
            results: list[str] = []
            for sentence in sentences:
                translated = await self.translate_idiomatic(
                    sentence, target_lang=lang, context=context
                )
                results.append(translated)
            return results

        tasks = [asyncio.create_task(_translate_to_lang(lang)) for lang in target_langs]
        translations = await asyncio.gather(*tasks)

        return {lang: trans for lang, trans in zip(target_langs, translations)}

    # ------------------------------------------------------------------
    # TTS
    # ------------------------------------------------------------------

    async def generate_tts(
        self,
        text: str,
        language: str,
        output_path: str | Path,
        voice: str | None = None,
    ) -> Path:
        """Generate neural TTS audio via the ``edge-tts`` CLI.

        Args:
            text: The text to synthesise.
            language: Language code used to select the default voice.
            output_path: Destination path for the MP3 file.
            voice: Explicit edge-tts voice name.  When omitted the voice is
                chosen from :data:`TTS_VOICES` based on *language*.

        Returns:
            The *output_path* (as a ``Path``).
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        selected_voice = voice or get_voice(language)

        cmd: list[str] = [
            "edge-tts",
            "--voice",
            selected_voice,
            "--text",
            text,
            "--write-media",
            str(output_path),
        ]

        logger.debug("Running edge-tts: %s", cmd)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()

        if proc.returncode != 0:
            err_msg = stderr.decode("utf-8", errors="replace") if stderr else ""
            raise RuntimeError(
                f"edge-tts exited with code {proc.returncode}: {err_msg.strip()}"
            )

        logger.debug("TTS audio written to %s", output_path)
        return output_path

    # ------------------------------------------------------------------
    # Learning card
    # ------------------------------------------------------------------

    async def generate_learning_card(
        self,
        sentence: str,
        target_langs: list[str],
        output_dir: str | Path,
        original_audio_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Produce a learning card with translations and TTS audio.

        Args:
            sentence: The English source sentence.
            target_langs: Language codes to translate into.
            output_dir: Directory where TTS MP3 files will be written.
            original_audio_path: Optional path to the original English audio
                clip (referenced as-is, not re-encoded).

        Returns:
            A dictionary with the shape::

                {
                    "original": {"text": str, "audio": str | None},
                    "translations": {
                        "<lang>": {"text": str, "audio": str},
                        …
                    },
                }
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Translate to all target languages
        translations_map = await self.translate_batch(
            [sentence], target_langs, context=None
        )

        # 2. Generate TTS for each translation concurrently
        tts_results: dict[str, Path] = {}

        async def _tts_for_lang(lang: str) -> tuple[str, Path]:
            translated_text = translations_map[lang][0]
            dest = output_dir / f"{lang}.mp3"
            path = await self.generate_tts(translated_text, lang, dest)
            return lang, path

        tts_tasks = [asyncio.create_task(_tts_for_lang(lang)) for lang in target_langs]
        for task in asyncio.as_completed(tts_tasks):
            lang, path = await task
            tts_results[lang] = path

        # 3. Build the card dict
        card: dict[str, Any] = {
            "original": {
                "text": sentence,
                "audio": str(original_audio_path) if original_audio_path else None,
            },
            "translations": {},
        }

        for lang in target_langs:
            card["translations"][lang] = {
                "text": translations_map[lang][0],
                "audio": str(tts_results[lang]),
            }

        return card
