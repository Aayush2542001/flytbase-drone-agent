"""Local DCSASS source discovery and sequential video assembly."""

from __future__ import annotations

import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class DcsassVideo:
    source_id: str
    label: str
    category: str
    filename: str
    group_path: Path
    parts: tuple[Path, ...]


def get_dataset_root() -> Path:
    configured_root = os.getenv("DCSASS_DATASET_PATH", "").strip()
    if configured_root:
        return Path(configured_root).expanduser().resolve()
    return (
        Path(__file__).resolve().parents[2]
        / "Drone videos"
        / "Kaggle"
        / "archive"
        / "DCSASS Dataset"
    )


def list_dcsass_videos(dataset_root: Path | str) -> tuple[DcsassVideo, ...]:
    """Find original recordings represented by numerically numbered segment files."""
    root = Path(dataset_root).expanduser()
    if not root.is_dir():
        raise ValueError(
            f"DCSASS dataset folder was not found: {root}. "
            "Set DCSASS_DATASET_PATH to its location."
        )

    videos: list[DcsassVideo] = []
    for category_path in sorted(root.iterdir(), key=lambda path: path.name.casefold()):
        if not category_path.is_dir() or category_path.name.casefold() == "labels":
            continue
        for group_path in sorted(
            category_path.iterdir(), key=lambda path: path.name.casefold()
        ):
            if not group_path.is_dir() or group_path.suffix.casefold() != ".mp4":
                continue
            prefix = f"{group_path.stem}_"
            numbered_parts: dict[int, Path] = {}
            for path in group_path.iterdir():
                match = re.fullmatch(
                    re.escape(prefix) + r"(\d+)\.mp4",
                    path.name,
                    re.IGNORECASE,
                )
                if match and path.is_file():
                    index = int(match.group(1))
                    if index in numbered_parts:
                        raise ValueError(
                            f"Duplicate DCSASS segment number {index} in {group_path}."
                        )
                    numbered_parts[index] = path
            if not numbered_parts:
                raise ValueError(f"No numbered MP4 segments were found in {group_path}.")

            indices = sorted(numbered_parts)
            if indices[0] != 0 or indices != list(range(indices[-1] + 1)):
                raise ValueError(
                    f"DCSASS segments in {group_path} must be numbered continuously "
                    "starting at 0."
                )
            parts = tuple(numbered_parts[index] for index in indices)
            source_id = group_path.relative_to(root).as_posix()
            videos.append(
                DcsassVideo(
                    source_id=source_id,
                    label=f"{category_path.name} · {group_path.name}",
                    category=category_path.name,
                    filename=group_path.name,
                    group_path=group_path,
                    parts=parts,
                )
            )

    if not videos:
        raise ValueError(f"No DCSASS recordings were found under {root}.")
    return tuple(videos)


def combine_dcsass_video(
    video: DcsassVideo,
    *,
    max_duration_seconds: float | None = None,
) -> bytes:
    """Join ordered segments into an MP4, optionally stopping at a duration limit."""
    if not video.parts:
        raise ValueError(f"No video segments were found for {video.source_id}.")
    if max_duration_seconds is not None and (
        not math.isfinite(max_duration_seconds) or max_duration_seconds <= 0
    ):
        raise ValueError("Maximum video duration must be positive and finite.")

    with tempfile.TemporaryDirectory(prefix="dcsass-") as directory:
        output_path = Path(directory) / "combined.mp4"
        writer = None
        expected_format: tuple[float, int, int] | None = None
        max_frames: int | None = None
        total_frames_written = 0
        try:
            for part in video.parts:
                capture = cv2.VideoCapture(str(part))
                if not capture.isOpened():
                    capture.release()
                    raise ValueError(f"Could not open DCSASS segment: {part.name}.")
                try:
                    fps = float(capture.get(cv2.CAP_PROP_FPS))
                    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    if fps <= 0 or width <= 0 or height <= 0:
                        raise ValueError(
                            f"Could not read video properties for {part.name}."
                        )
                    current_format = (fps, width, height)
                    if expected_format is None:
                        expected_format = current_format
                        if max_duration_seconds is not None:
                            max_frames = int(max_duration_seconds * fps)
                            if max_frames < 1:
                                raise ValueError(
                                    "Maximum video duration is shorter than one frame."
                                )
                        writer = cv2.VideoWriter(
                            str(output_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (width, height),
                        )
                        if not writer.isOpened():
                            writer.release()
                            raise ValueError(
                                "This server cannot create the combined DCSASS video."
                            )
                    elif (
                        abs(current_format[0] - expected_format[0]) > 0.01
                        or current_format[1:] != expected_format[1:]
                    ):
                        raise ValueError(
                            f"DCSASS segment {part.name} has different frame "
                            "dimensions or frame rate from the rest of the recording."
                        )

                    frames_written = 0
                    while max_frames is None or total_frames_written < max_frames:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        writer.write(frame)
                        frames_written += 1
                        total_frames_written += 1
                    if frames_written == 0:
                        raise ValueError(f"No readable frames were found in {part.name}.")
                finally:
                    capture.release()
                if max_frames is not None and total_frames_written >= max_frames:
                    break
        except cv2.error as exc:
            raise ValueError(f"Unable to combine DCSASS video: {exc}") from exc
        finally:
            if writer is not None:
                writer.release()

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise ValueError(f"Could not create the combined video for {video.source_id}.")
        return output_path.read_bytes()
