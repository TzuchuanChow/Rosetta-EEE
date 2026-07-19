"""Screenshot extraction service for video frames at subtitle timestamps.

Uses ffmpeg for frame-accurate extraction and Pillow for contact-sheet
generation.  Frames are saved as JPEG by default — a good balance between
quality and file size for language-learning review cards.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Standalone utility — ffprobe for video metadata
# ---------------------------------------------------------------------------


def get_video_info(video_path: Path) -> dict:
    """Return basic video metadata using ffprobe.

    Parameters
    ----------
    video_path:
        Path to the video file.

    Returns
    -------
    dict
        Keys: ``duration_ms``, ``width``, ``height``, ``fps``.

    Raises
    ------
    FileNotFoundError
        If *video_path* does not exist.
    RuntimeError
        If ffprobe is not installed or cannot parse the file.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,duration",
                "-show_entries", "format=duration",
                "-of", "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "ffprobe not found. Please install ffmpeg (which includes ffprobe)."
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"ffprobe failed on {video_path}: {exc.stderr}"
        ) from exc

    info = json.loads(result.stdout)

    # Gather stream info.
    streams = info.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in {video_path}")

    stream = streams[0]
    width = stream.get("width")
    height = stream.get("height")

    # r_frame_rate is a fraction string like "24000/1001" or "30/1".
    fps_str = stream.get("r_frame_rate", "0/1")
    try:
        num, den = fps_str.split("/")
        fps = float(num) / float(den) if float(den) != 0 else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0

    # Prefer stream duration; fall back to format duration.
    stream_duration = stream.get("duration")
    if stream_duration is None:
        stream_duration = info.get("format", {}).get("duration")
    duration_ms = int(float(stream_duration or 0) * 1000)

    return {
        "duration_ms": duration_ms,
        "width": width,
        "height": height,
        "fps": round(fps, 2),
    }


# ---------------------------------------------------------------------------
# ScreenshotExtractor
# ---------------------------------------------------------------------------


class ScreenshotExtractor:
    """Extract video frames at subtitle timestamps and create contact sheets.

    Parameters
    ----------
    ffmpeg_path:
        Path (or command name) for the ffmpeg binary.
    output_dir:
        Root directory where screenshots are stored.  Each sentence gets its
        own sub-directory: ``{output_dir}/{sentence_id}/``.
    """

    def __init__(
        self,
        ffmpeg_path: str = "ffmpeg",
        output_dir: str | Path = "./data/screenshots",
    ) -> None:
        self.ffmpeg_path = ffmpeg_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Single-frame extraction
    # ------------------------------------------------------------------

    def extract_frame(
        self,
        video_path: str | Path,
        timestamp_ms: int,
        output_path: str | Path | None = None,
        quality: int = 2,
    ) -> Path:
        """Extract a single frame at a specific timestamp.

        Parameters
        ----------
        video_path:
            Path to the source video file.
        timestamp_ms:
            Timestamp in milliseconds.
        output_path:
            Destination path for the JPEG.  If ``None``, the filename is
            derived from the video name and timestamp.
        quality:
            ffmpeg ``-q:v`` value (JPEG quality scale).  Lower = better:
            ``2`` is very good, ``5`` is decent, ``31`` is worst.

        Returns
        -------
        Path
            Path to the saved screenshot.

        Raises
        ------
        FileNotFoundError
            If *video_path* does not exist.
        RuntimeError
            If ffmpeg fails (not installed, invalid timestamp, corrupt video).
        """
        source = Path(video_path)
        if not source.exists():
            raise FileNotFoundError(f"Video file not found: {source}")

        if output_path is None:
            output_path = self.output_dir / f"{source.stem}_{timestamp_ms}ms.jpg"

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        timestamp_sec = timestamp_ms / 1000.0

        cmd = [
            self.ffmpeg_path,
            "-ss", str(timestamp_sec),
            "-i", str(source),
            "-vframes", "1",
            "-q:v", str(quality),
            "-y",
            str(output),
        ]

        logger.debug(
            "Extracting frame @ %d ms from %s → %s",
            timestamp_ms,
            source.name,
            output.name,
        )

        self._run_ffmpeg(cmd, source)

        if not output.exists():
            raise RuntimeError(
                f"ffmpeg completed but no output file was created: {output}"
            )

        return output

    # ------------------------------------------------------------------
    # Sentence-based extraction
    # ------------------------------------------------------------------

    def extract_frames_for_sentences(
        self,
        video_path: str | Path,
        sentences: list[dict],
        mode: str = "midpoint",
        quality: int = 2,
    ) -> list[dict]:
        """Extract frames for multiple sentences.

        For each sentence dict (which must contain ``id``, ``start_ms``, and
        ``end_ms``), one or more frames are extracted depending on *mode*:

        ============  ========================================================
        mode          behaviour
        ============  ========================================================
        ``midpoint``  one frame at ``(start_ms + end_ms) / 2``
        ``start``     one frame at ``start_ms``
        ``end``       one frame at ``end_ms``
        ``all``       three frames: start, midpoint, and end
        ============  ========================================================

        Parameters
        ----------
        video_path:
            Path to the source video file.
        sentences:
            List of sentence dicts, each with keys ``id``, ``start_ms``,
            ``end_ms``.
        mode:
            Extraction mode (see table above).  Default: ``midpoint``.
        quality:
            ffmpeg ``-q:v`` quality value (lower = better).

        Returns
        -------
        list[dict]
            Each result dict has keys ``sentence_id`` (str) and
            ``screenshot_paths`` (list[str]).
        """
        valid_modes = {"midpoint", "start", "end", "all"}
        if mode not in valid_modes:
            raise ValueError(
                f"Invalid mode '{mode}'. Must be one of {sorted(valid_modes)}."
            )

        results: list[dict] = []

        for sentence in sentences:
            sentence_id = str(sentence["id"])
            start_ms = int(sentence["start_ms"])
            end_ms = int(sentence["end_ms"])

            # Build the per-sentence output sub-directory.
            sentence_dir = self.output_dir / sentence_id
            sentence_dir.mkdir(parents=True, exist_ok=True)

            timestamps: list[tuple[str, int]] = []

            if mode == "midpoint":
                mid = (start_ms + end_ms) // 2
                timestamps.append(("mid", mid))
            elif mode == "start":
                timestamps.append(("start", start_ms))
            elif mode == "end":
                timestamps.append(("end", end_ms))
            elif mode == "all":
                mid = (start_ms + end_ms) // 2
                timestamps.extend([
                    ("start", start_ms),
                    ("mid", mid),
                    ("end", end_ms),
                ])

            paths: list[str] = []
            for label, ts_ms in timestamps:
                output_path = sentence_dir / f"{sentence_id}_{label}.jpg"
                self.extract_frame(video_path, ts_ms, output_path, quality)
                paths.append(str(output_path))

            results.append({
                "sentence_id": sentence_id,
                "screenshot_paths": paths,
            })

        logger.info(
            "Extracted frames for %d sentences (mode=%s) from %s",
            len(sentences),
            mode,
            Path(video_path).name,
        )

        return results

    # ------------------------------------------------------------------
    # Batch extraction (parallel)
    # ------------------------------------------------------------------

    def extract_batch(
        self,
        video_path: str | Path,
        sentence_batch: list[dict],
        mode: str = "midpoint",
        max_workers: int | None = None,
    ) -> list[dict]:
        """Efficient batch extraction using parallel subprocesses.

        For ffmpeg, running separate commands in parallel is actually faster
        than trying to extract multiple frames with a single ffmpeg invocation
        (``-vf select`` with complex filters is error-prone and slow for large
        batches).

        Parameters
        ----------
        video_path:
            Path to the source video file.
        sentence_batch:
            List of sentence dicts (see
            :meth:`extract_frames_for_sentences`).
        mode:
            Extraction mode (see :meth:`extract_frames_for_sentences`).
        max_workers:
            Maximum number of parallel ffmpeg processes.  Defaults to
            ``min(os.cpu_count() or 4, len(sentence_batch))``.

        Returns
        -------
        list[dict]
            Same shape as :meth:`extract_frames_for_sentences`.
        """
        valid_modes = {"midpoint", "start", "end", "all"}
        if mode not in valid_modes:
            raise ValueError(
                f"Invalid mode '{mode}'. Must be one of {sorted(valid_modes)}."
            )

        source = Path(video_path)
        if not source.exists():
            raise FileNotFoundError(f"Video file not found: {source}")

        # Build flat list of single-frame extraction tasks.
        tasks: list[dict] = []  # {sentence_id, label, timestamp_ms}

        for sentence in sentence_batch:
            sentence_id = str(sentence["id"])
            start_ms = int(sentence["start_ms"])
            end_ms = int(sentence["end_ms"])

            if mode == "midpoint":
                mid = (start_ms + end_ms) // 2
                tasks.append({
                    "sentence_id": sentence_id,
                    "label": "mid",
                    "timestamp_ms": mid,
                })
            elif mode == "start":
                tasks.append({
                    "sentence_id": sentence_id,
                    "label": "start",
                    "timestamp_ms": start_ms,
                })
            elif mode == "end":
                tasks.append({
                    "sentence_id": sentence_id,
                    "label": "end",
                    "timestamp_ms": end_ms,
                })
            elif mode == "all":
                mid = (start_ms + end_ms) // 2
                tasks.extend([
                    {"sentence_id": sentence_id, "label": "start", "timestamp_ms": start_ms},
                    {"sentence_id": sentence_id, "label": "mid", "timestamp_ms": mid},
                    {"sentence_id": sentence_id, "label": "end", "timestamp_ms": end_ms},
                ])

        if max_workers is None:
            max_workers = min(os.cpu_count() or 4, len(tasks)) if tasks else 1

        # Group results by sentence_id.
        grouped: dict[str, list[str]] = {
            str(s["id"]): [] for s in sentence_batch
        }

        def _extract_one(task: dict) -> tuple[str, str]:
            sentence_id = task["sentence_id"]
            label = task["label"]
            ts_ms = task["timestamp_ms"]

            sentence_dir = self.output_dir / sentence_id
            sentence_dir.mkdir(parents=True, exist_ok=True)

            output_path = sentence_dir / f"{sentence_id}_{label}.jpg"
            self.extract_frame(source, ts_ms, output_path)
            return sentence_id, str(output_path)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_extract_one, task): task
                for task in tasks
            }

            for future in as_completed(futures):
                try:
                    sid, path_str = future.result()
                    grouped[sid].append(path_str)
                except Exception as exc:
                    task = futures[future]
                    logger.error(
                        "Failed to extract frame for %s/%s: %s",
                        task["sentence_id"],
                        task["label"],
                        exc,
                    )
                    raise

        results: list[dict] = [
            {"sentence_id": sid, "screenshot_paths": paths}
            for sid, paths in grouped.items()
        ]

        logger.info(
            "Batch extracted %d frames for %d sentences (mode=%s) from %s",
            len(tasks),
            len(results),
            mode,
            source.name,
        )

        return results

    # ------------------------------------------------------------------
    # Contact sheet
    # ------------------------------------------------------------------

    def create_contact_sheet(
        self,
        screenshot_paths: list[Path],
        output_path: str | Path,
        columns: int = 4,
        label: str | None = None,
    ) -> Path:
        """Create a contact sheet (grid of thumbnails) from screenshots.

        Parameters
        ----------
        screenshot_paths:
            Ordered list of screenshot file paths to arrange in the grid.
        output_path:
            Destination path for the contact sheet image (JPEG).
        columns:
            Number of columns in the grid.  Default: 4.
        label:
            Optional caption rendered at the top of the image.

        Returns
        -------
        Path
            *output_path*.

        Raises
        ------
        ValueError
            If *screenshot_paths* is empty.
        RuntimeError
            If Pillow is not installed.
        """
        if not screenshot_paths:
            raise ValueError("screenshot_paths must not be empty.")

        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            raise RuntimeError(
                "Pillow is required for create_contact_sheet(). "
                "Install it with: pip install Pillow"
            )

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        # Open all images and determine a uniform thumbnail size.
        images: list[Image.Image] = []
        max_w, max_h = 0, 0
        for p in screenshot_paths:
            img = Image.open(p).convert("RGB")
            images.append(img)
            max_w = max(max_w, img.width)
            max_h = max(max_h, img.height)

        # Resize all images to the same size for a clean grid.
        thumb_w = max_w
        thumb_h = max_h

        resized: list[Image.Image] = []
        for img in images:
            if img.size != (thumb_w, thumb_h):
                img = img.resize((thumb_w, thumb_h), Image.LANCZOS)
            resized.append(img)

        rows = (len(resized) + columns - 1) // columns

        # Optional label height.
        label_height = 0
        if label:
            label_height = 40

        canvas_w = columns * thumb_w
        canvas_h = rows * thumb_h + label_height

        canvas = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
        draw = ImageDraw.Draw(canvas)

        # Draw label if provided.
        if label:
            try:
                font = ImageFont.truetype(
                    "/System/Library/Fonts/Helvetica.ttc", 20
                )
            except OSError:
                try:
                    font = ImageFont.truetype(
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20
                    )
                except OSError:
                    font = ImageFont.load_default()

            draw.text(
                (10, 10),
                label,
                fill=(0, 0, 0),
                font=font,
            )

        # Paste thumbnails into the grid.
        for idx, img in enumerate(resized):
            col = idx % columns
            row = idx // columns
            x = col * thumb_w
            y = row * thumb_h + label_height
            canvas.paste(img, (x, y))

        canvas.save(str(output), "JPEG", quality=90)
        logger.info(
            "Contact sheet saved: %s (%dx%d grid)",
            output.name,
            columns,
            rows,
        )

        return output

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_ffmpeg(self, cmd: list[str], source: Path) -> None:
        """Run an ffmpeg command with error handling.

        Parameters
        ----------
        cmd:
            The full ffmpeg command-line as a list of strings.
        source:
            The source video path (used in error messages only).

        Raises
        ------
        RuntimeError
            If ffmpeg exits with a non-zero return code.
        """
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            raise RuntimeError(
                f"ffmpeg not found at '{self.ffmpeg_path}'. "
                "Please install ffmpeg or set the correct path."
            )

        if result.returncode != 0:
            # Collapse multi-line stderr for a clean log message.
            stderr = result.stderr.strip().replace("\n", " | ")
            raise RuntimeError(
                f"ffmpeg failed (exit {result.returncode}) on {source.name}: {stderr}"
            )
