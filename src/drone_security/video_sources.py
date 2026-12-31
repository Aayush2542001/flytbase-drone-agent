"""Discovery and preparation of the standalone anomaly-video collection."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2


SUPPORTED_VIDEO_SUFFIXES = {".avi", ".mpeg", ".mpg", ".mp4"}


@dataclass(frozen=True)
class AnomalyVideo:
    source_id: str
    category: str
    filename: str
    path: Path


def get_anomaly_videos_root() -> Path:
    configured_root = os.getenv("ANOMALY_VIDEOS_PATH", "").strip()
    if configured_root:
        return Path(configured_root).expanduser().resolve()
    return (
        Path(__file__).resolve().parents[2]
        / "Drone videos"
        / "Anomaly-Videos-Part-3"
    )


def get_sample_videos_root() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_videos"


def list_sample_videos(root: Path | str) -> tuple[AnomalyVideo, ...]:
    """List standalone videos from the repository sample folder."""
    sample_root = Path(root).expanduser()
    if not sample_root.is_dir():
        raise ValueError(f"Sample video folder was not found: {sample_root}.")

    paths = sorted(
        (
            path
            for path in sample_root.iterdir()
            if path.is_file() and path.suffix.casefold() in SUPPORTED_VIDEO_SUFFIXES
        ),
        key=lambda path: path.name.casefold(),
    )
    return tuple(
        AnomalyVideo(
            source_id=path.name,
            category="Samples",
            filename=path.name,
            path=path,
        )
        for path in paths
    )


def list_anomaly_videos(root: Path | str) -> tuple[AnomalyVideo, ...]:
    """List supported video files directly within category folders."""
    dataset_root = Path(root).expanduser()
    if not dataset_root.is_dir():
        raise ValueError(f"Anomaly video folder was not found: {dataset_root}.")

    videos = [
        AnomalyVideo(
            source_id=path.relative_to(dataset_root).as_posix(),
            category=category.name,
            filename=path.name,
            path=path,
        )
        for category in sorted(
            dataset_root.iterdir(), key=lambda path: path.name.casefold()
        )
        if category.is_dir()
        for path in sorted(category.iterdir(), key=lambda path: path.name.casefold())
        if path.is_file() and path.suffix.casefold() in SUPPORTED_VIDEO_SUFFIXES
    ]
    if not videos:
        raise ValueError(f"No supported videos were found under {dataset_root}.")
    return tuple(videos)


def load_anomaly_video(
    video: AnomalyVideo,
    *,
    max_duration_seconds: float,
) -> bytes:
    """Read a standalone video, truncating it when it exceeds the duration limit."""
    if not math.isfinite(max_duration_seconds) or max_duration_seconds <= 0:
        raise ValueError("Maximum video duration must be positive and finite.")
    if video.path.suffix.casefold() not in SUPPORTED_VIDEO_SUFFIXES:
        raise ValueError(f"Unsupported anomaly video format: {video.path.suffix}.")

    try:
        capture = cv2.VideoCapture(str(video.path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Could not open anomaly video: {video.filename}.")

            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
                raise ValueError(
                    f"Could not read video properties for {video.filename}."
                )

            max_frames = int(max_duration_seconds * fps)
            if max_frames < 1:
                raise ValueError("Maximum video duration is shorter than one frame.")
            if frame_count <= max_frames:
                return video.path.read_bytes()

            with tempfile.TemporaryDirectory(prefix="anomaly-video-") as directory:
                output_path = Path(directory) / "first-minute.mp4"
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    writer.release()
                    raise ValueError("Could not create a trimmed anomaly video.")

                frames_written = 0
                try:
                    while frames_written < max_frames:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        writer.write(frame)
                        frames_written += 1
                finally:
                    writer.release()

                if frames_written == 0 or not output_path.is_file():
                    raise ValueError(
                        f"No readable frames were found in {video.filename}."
                    )
                return output_path.read_bytes()
        finally:
            capture.release()
    except cv2.error as exc:
        raise ValueError(f"Unable to trim anomaly video {video.filename}: {exc}") from exc


def prepare_uploaded_video(
    video_bytes: bytes,
    filename: str,
    *,
    max_duration_seconds: float,
) -> bytes:
    """Prepare a browser-selected standalone video using a temporary local copy."""
    safe_filename = Path(filename).name
    if not video_bytes:
        raise ValueError("The selected video is empty.")
    if Path(safe_filename).suffix.casefold() not in SUPPORTED_VIDEO_SUFFIXES:
        raise ValueError(f"Unsupported video format: {Path(safe_filename).suffix}.")

    with tempfile.TemporaryDirectory(prefix="selected-video-") as directory:
        path = Path(directory) / safe_filename
        path.write_bytes(video_bytes)
        video = AnomalyVideo(
            source_id=safe_filename,
            category="Selected file",
            filename=safe_filename,
            path=path,
        )
        return load_anomaly_video(
            video,
            max_duration_seconds=max_duration_seconds,
        )
