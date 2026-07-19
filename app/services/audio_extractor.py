"""Audio extraction service for clipping, stitching, and normalising
audio segments from video files.

Uses ffmpeg (via ffmpeg-python) for frame-accurate extraction, concatenation,
and loudness normalisation (pyloudnorm, EBU R128).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path

import ffmpeg  # type: ignore[import-untyped]
import numpy as np
import pyloudnorm as pyln  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def get_audio_duration(file_path: Path) -> float:
    """Return the duration of *file_path* in **milliseconds** using ffprobe.

    Raises :exc:`FileNotFoundError` if the file does not exist.
    Raises :exc:`RuntimeError` if ffprobe cannot parse the file.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Media file not found: {file_path}")

    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"ffprobe failed on {file_path}: {exc.stderr}"
        ) from exc

    info = json.loads(result.stdout)
    duration_sec = float(info["format"]["duration"])
    return duration_sec * 1000.0


def is_valid_media(file_path: Path) -> bool:
    """Return ``True`` if ffprobe can read *file_path* as a media file."""
    try:
        get_audio_duration(file_path)
    except (FileNotFoundError, RuntimeError):
        return False
    return True


# ---------------------------------------------------------------------------
# AudioExtractor
# ---------------------------------------------------------------------------


class AudioExtractor:
    """Extract, batch-extract, stitch, and normalise audio clips.

    Parameters
    ----------
    ffmpeg_path:
        Path (or command name) for the ffmpeg binary.
    padding_ms:
        Milliseconds of extra audio to include before *start_ms* and after
        *end_ms* of every extracted clip.  Clamped so the seek position never
        goes below 0.
    silence_gap_ms:
        Milliseconds of silence inserted between consecutive clips when
        stitching.
    """

    def __init__(
        self,
        ffmpeg_path: str = "ffmpeg",
        padding_ms: int = 100,
        silence_gap_ms: int = 500,
    ) -> None:
        self.ffmpeg_path = ffmpeg_path
        self.padding_ms = padding_ms
        self.silence_gap_ms = silence_gap_ms

    # ------------------------------------------------------------------
    # Single-clip extraction
    # ------------------------------------------------------------------

    def extract_clip(
        self,
        source_path: str | Path,
        start_ms: int,
        end_ms: int,
        output_path: str | Path,
    ) -> Path:
        """Extract a single audio clip from *source_path*.

        Parameters
        ----------
        source_path:
            Path to the source media file.
        start_ms:
            Start time in milliseconds (inclusive).
        end_ms:
            End time in milliseconds (exclusive).
        output_path:
            Destination path for the MP3 clip.

        Returns
        -------
        Path
            *output_path*.

        Raises
        ------
        FileNotFoundError
            If *source_path* does not exist.
        """
        source = Path(source_path)
        output = Path(output_path)

        if not source.exists():
            raise FileNotFoundError(f"Source file not found: {source}")

        # Apply padding, clamped so we never seek before 0 ms.
        padded_start = max(0, start_ms - self.padding_ms)
        padded_end = end_ms + self.padding_ms
        duration_ms = padded_end - padded_start

        start_sec = padded_start / 1000.0
        duration_sec = duration_ms / 1000.0

        logger.debug(
            "Extracting clip: %s  [%d–%d ms] + %d ms padding  →  %s",
            source.name,
            start_ms,
            end_ms,
            self.padding_ms,
            output.name,
        )

        # Ensure output directory exists.
        output.parent.mkdir(parents=True, exist_ok=True)

        (
            ffmpeg
            .input(str(source), ss=start_sec)
            .output(
                str(output),
                t=duration_sec,
                acodec="libmp3lame",
                ab="192k",
            )
            .overwrite_output()
            .run(cmd=self.ffmpeg_path, quiet=True)
        )

        return output

    # ------------------------------------------------------------------
    # Batch extraction
    # ------------------------------------------------------------------

    def extract_clips_batch(
        self,
        source_path: str | Path,
        clips: list[tuple[int, int, str]],
        output_dir: str | Path,
    ) -> list[Path]:
        """Extract multiple clips from the same source file.

        Parameters
        ----------
        source_path:
            Path to the source media file.
        clips:
            List of ``(start_ms, end_ms, sentence_id)`` tuples.  Each
            *sentence_id* is used as the output filename stem.
        output_dir:
            Directory where the individual MP3 clips are written.

        Returns
        -------
        list[Path]
            Output file paths in the same order as *clips*.
        """
        source = Path(source_path)
        if not source.exists():
            raise FileNotFoundError(f"Source file not found: {source}")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        output_paths: list[Path] = []
        for start_ms, end_ms, sentence_id in clips:
            clip_path = out_dir / f"{sentence_id}.mp3"
            self.extract_clip(source, start_ms, end_ms, clip_path)
            output_paths.append(clip_path)

        logger.info(
            "Batch extracted %d clips from %s", len(clips), source.name
        )
        return output_paths

    # ------------------------------------------------------------------
    # Stitching
    # ------------------------------------------------------------------

    def stitch_clips(
        self,
        clip_paths: list[Path],
        output_path: str | Path,
        crossfade_ms: int = 0,
    ) -> Path:
        """Concatenate audio clips using ffmpeg concat demuxer.

        Inserts *silence_gap_ms* of silence between clips (or crossfades if
        *crossfade_ms* > 0).  Result is loudness-normalised via ffmpeg loudnorm.

        Parameters
        ----------
        clip_paths:
            Ordered list of MP3/audio files to stitch.
        output_path:
            Destination path for the stitched file.
        crossfade_ms:
            If > 0, apply crossfade between clips instead of silence gaps.

        Returns
        -------
        Path
            *output_path*.
        """
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        if not clip_paths:
            # Edge case: no clips — produce a short silent file.
            (
                ffmpeg
                .input("anullsrc=r=44100:cl=mono", f="lavfi", t=0.2)
                .output(str(output), acodec="libmp3lame", audio_bitrate="192k")
                .overwrite_output()
                .run(quiet=True)
            )
            return output

        # Build ffmpeg concat using a temporary file list.
        # For silence gaps, we generate silent WAV files and insert them.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            concat_entries: list[Path] = []

            for i, clip in enumerate(clip_paths):
                concat_entries.append(Path(clip))

                if i < len(clip_paths) - 1:
                    gap_ms = crossfade_ms if crossfade_ms > 0 else self.silence_gap_ms
                    gap_sec = gap_ms / 1000.0
                    gap_file = tmp / f"gap_{i}.wav"
                    (
                        ffmpeg
                        .input(f"anullsrc=r=44100:cl=mono", f="lavfi", t=gap_sec)
                        .output(str(gap_file), acodec="pcm_s16le")
                        .overwrite_output()
                        .run(quiet=True)
                    )
                    concat_entries.append(gap_file)

            # Write concat list for ffmpeg concat demuxer
            list_file = tmp / "concat_list.txt"
            with open(list_file, "w") as f:
                for entry in concat_entries:
                    f.write(f"file '{entry.absolute()}'\n")

            # Concatenate with loudnorm for EBU R128 normalisation
            (
                ffmpeg
                .input(str(list_file), format="concat", safe=0)
                .output(
                    str(output),
                    acodec="libmp3lame",
                    audio_bitrate="192k",
                    af="loudnorm=I=-23:LRA=7:TP=-1",
                )
                .overwrite_output()
                .run(quiet=True)
            )

        logger.info("Stitched %d clips → %s", len(clip_paths), output.name)
        return output

    # ------------------------------------------------------------------
    # Loudness normalisation
    # ------------------------------------------------------------------

    def normalize_loudness(self, audio_path: Path) -> Path:
        """Normalise an MP3 file to -23 LUFS (EBU R128) in-place via ffmpeg.

        Parameters
        ----------
        audio_path:
            Path to the audio file to normalise (overwritten).

        Returns
        -------
        Path
            *audio_path* (the same file, normalised).
        """
        tmp_path = audio_path.with_suffix(".tmp.mp3")
        (
            ffmpeg
            .input(str(audio_path))
            .output(
                str(tmp_path),
                acodec="libmp3lame",
                audio_bitrate="192k",
                af="loudnorm=I=-23:LRA=7:TP=-1",
            )
            .overwrite_output()
            .run(quiet=True)
        )
        tmp_path.replace(audio_path)
        logger.info("Loudness-normalised: %s", audio_path.name)
        return audio_path
