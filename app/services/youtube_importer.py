"""YouTube / Bilibili subtitle importer using yt-dlp.

Downloads subtitles (and optionally video) from supported video platforms,
then hands the downloaded subtitle files off to ``SubtitleParser`` for
structured sentence extraction.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from app.services.subtitle_parser import SubtitleParser, ParseResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Domains / URL patterns that yt-dlp can handle.
_SUPPORTED_DOMAINS: tuple[str, ...] = (
    "youtube.com",
    "youtu.be",
    "bilibili.com",
    "b23.tv",
)

# Regex to extract a standard YouTube video ID (11 alphanumeric + _ - chars).
_YT_ID_RE: re.Pattern[str] = re.compile(
    r"(?:v=|/v/|youtu\.be/|/embed/|/shorts/)([A-Za-z0-9_-]{11})"
)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _check_ytdlp_installed() -> bool:
    """Return ``True`` if ``yt-dlp`` is available on ``$PATH``."""
    try:
        subprocess.run(
            ["yt-dlp", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
    return True


def is_supported_url(url: str) -> bool:
    """Return ``True`` if *url* is a known video-platform URL."""
    lower = url.lower()
    return any(domain in lower for domain in _SUPPORTED_DOMAINS)


def extract_video_id(url: str) -> str | None:
    """Extract a YouTube video ID from *url*, or ``None`` if not found."""
    m = _YT_ID_RE.search(url)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# YouTubeImporter
# ---------------------------------------------------------------------------


class YouTubeImporter:
    """Download subtitles (and optionally video) from YouTube / Bilibili.

    Parameters
    ----------
    output_dir:
        Destination directory for downloaded files.  Created if it does not
        exist.
    """

    def __init__(self, output_dir: str | Path = "./data/subtitles") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not _check_ytdlp_installed():
            raise RuntimeError(
                "yt-dlp is not installed or not found on $PATH. "
                "Install it with: pip install yt-dlp"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def import_subtitles(
        self,
        url: str,
        languages: list[str] | None = None,
        download_video: bool = False,
        prefer_auto_generated: bool = False,
    ) -> dict[str, Any]:
        """Download subtitles from a YouTube or Bilibili video.

        Parameters
        ----------
        url:
            YouTube or Bilibili video URL.
        languages:
            List of subtitle language codes to download (e.g. ``["en", "ja"]``).
            Defaults to ``["en"]``.
        download_video:
            If ``True``, also download the video file alongside the subtitles.
        prefer_auto_generated:
            If ``True``, prefer YouTube's auto-generated captions over
            manually-uploaded ones.

        Returns
        -------
        dict
            A dictionary with keys ``title``, ``video_path``, ``subtitle_files``,
            and ``metadata``.  See :meth:`import_subtitles` docstring for the
            full schema.

        Raises
        ------
        ValueError
            If *url* is not a supported platform or no subtitles are available.
        RuntimeError
            If the yt-dlp process fails.
        """
        _languages = languages or ["en"]

        # Build a unique sub-directory so concurrent downloads don't collide.
        session_dir = self.output_dir / uuid.uuid4().hex[:12]
        session_dir.mkdir(parents=True, exist_ok=True)

        # ---- Assemble yt-dlp arguments ----
        cmd: list[str] = [
            "yt-dlp",
            "--print-json",
            "--no-simulate",
            "--sub-langs", ",".join(_languages),
            "--convert-subs", "srt",
            "--output", str(session_dir / "%(title)s.%(ext)s"),
        ]

        if prefer_auto_generated:
            cmd.append("--write-auto-subs")
        else:
            cmd.append("--write-subs")

        if not download_video:
            cmd.append("--skip-download")

        cmd.append(url)

        # ---- Run yt-dlp ----
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
        except FileNotFoundError as exc:
            raise RuntimeError(
                "yt-dlp executable not found. Ensure it is installed and on $PATH."
            ) from exc

        if proc.returncode != 0:
            stderr_text = stderr.decode("utf-8", errors="replace").strip()
            # Detect common failure modes for friendlier messages.
            if "Video unavailable" in stderr_text or "Private video" in stderr_text:
                raise ValueError(
                    f"Video unavailable or private: {url}"
                )
            if (
                "no subtitles" in stderr_text.lower()
                or "could not find" in stderr_text.lower()
            ):
                raise ValueError(
                    f"No subtitles found for languages {_languages}"
                )
            raise RuntimeError(
                f"yt-dlp failed (exit {proc.returncode}): {stderr_text[:500]}"
            )

        # ---- Parse the JSON metadata printed by --print-json ----
        metadata: dict[str, Any] = {}
        title = "unknown"
        try:
            # --print-json may output a single JSON blob; grab the first one.
            lines = stdout.decode("utf-8", errors="replace").strip().splitlines()
            for line in lines:
                try:
                    parsed = json.loads(line)
                    title = parsed.get("title", title)
                    metadata = {
                        "duration": parsed.get("duration", 0),
                        "upload_date": parsed.get("upload_date", ""),
                        "channel": parsed.get("channel", ""),
                        "uploader": parsed.get("uploader", ""),
                        "webpage_url": parsed.get("webpage_url", url),
                        "extractor": parsed.get("extractor_key", ""),
                    }
                    break
                except json.JSONDecodeError:
                    continue
        except Exception:
            logger.warning("Could not parse yt-dlp JSON output; metadata may be empty.")

        # ---- Locate downloaded files ----
        video_path: str | None = None
        subtitle_files: list[dict[str, Any]] = []

        for entry in sorted(session_dir.iterdir()):
            suffix = entry.suffix.lower()

            # Video file
            if suffix in (".mp4", ".mkv", ".webm", ".flv", ".avi"):
                video_path = str(entry.resolve())

            # Subtitle file (converted to srt)
            elif suffix == ".srt":
                # Determine language from filename convention:
                #   yt-dlp names auto-subs like: "Title.en.srt" or "Title (auto).en.srt"
                stem = entry.stem
                lang = _guess_language(stem, entry.name)
                is_auto = "(auto)" in stem.lower() or "_auto" in stem.lower()

                subtitle_files.append({
                    "language": lang,
                    "path": str(entry.resolve()),
                    "format": "srt",
                    "is_auto_generated": is_auto,
                })

        if not subtitle_files:
            raise ValueError(
                f"No subtitle files were downloaded for languages {_languages}. "
                "The video may not have subtitles in the requested languages."
            )

        logger.info(
            "Imported '%s': %d subtitle file(s), video=%s",
            title,
            len(subtitle_files),
            "yes" if video_path else "no",
        )

        return {
            "title": title,
            "video_path": video_path,
            "subtitle_files": subtitle_files,
            "metadata": metadata,
        }

    # ------------------------------------------------------------------
    # Combined import + parse
    # ------------------------------------------------------------------

    async def import_and_parse(
        self,
        url: str,
        languages: list[str] | None = None,
        download_video: bool = True,
        media_type: str = "youtube",
    ) -> list[ParseResult]:
        """Download subtitles and parse them in one step.

        Parameters
        ----------
        url:
            YouTube or Bilibili video URL.
        languages:
            Subtitle language codes to download.  Defaults to ``["en"]``.
        download_video:
            If ``True``, also download the video file (for later screenshot or
            audio extraction workflows).
        media_type:
            Label attached to each parsed sentence's metadata under the key
            ``media_type``.

        Returns
        -------
        list[ParseResult]
            One ``ParseResult`` per downloaded subtitle file.
        """
        result = await self.import_subtitles(
            url=url,
            languages=languages,
            download_video=download_video,
        )

        parser = SubtitleParser()
        parsed_results: list[ParseResult] = []

        source_info: dict[str, Any] = {
            "title": result["title"],
            "media_type": media_type,
            "url": url,
            **result.get("metadata", {}),
        }

        for sub_file in result["subtitle_files"]:
            source = dict(source_info)
            source["language"] = sub_file["language"]
            source["is_auto_generated"] = sub_file["is_auto_generated"]

            parse_result = parser.parse_file(sub_file["path"], source_info=source)
            parsed_results.append(parse_result)

        logger.info(
            "Import+parse complete for '%s': %d language(s) parsed.",
            result["title"],
            len(parsed_results),
        )

        return parsed_results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _guess_language(stem: str, full_name: str) -> str:
    """Heuristically extract a language code from a yt-dlp filename.

    yt-dlp names can look like:
        "Video Title.en"          → "en"
        "Video Title.en_US"       → "en_US"
        "Video Title (auto).en"   → "en"
        "Video Title.en.vtt"      → stem = "Video Title.en", need the last segment

    We look for a final segment that matches a known language-tag pattern.
    """
    # Split the stem on dots — the last dot-separated part after the title is
    # typically the language tag.
    parts = stem.rsplit(".")
    if len(parts) >= 2:
        candidate = parts[-1].strip()
        # Clean off "(auto)" or "_auto" suffixes that get appended.
        candidate = re.sub(r"\s*\(auto\)", "", candidate).strip()
        candidate = re.sub(r"_auto$", "", candidate).strip()
        if re.match(r"^[a-z]{2,3}(_[A-Z]{2,3})?$", candidate):
            return candidate

    # Fallback: scan the whole filename for a known pattern
    m = re.search(r"\.([a-z]{2,3}(_[A-Z]{2})?)\.srt$", full_name, re.IGNORECASE)
    if m:
        return m.group(1)

    return "unknown"
