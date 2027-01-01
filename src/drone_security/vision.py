"""Native Gemini video analysis, frame indexing, and grounded analyst responses."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import cv2
from google import genai
from google.genai.errors import ContinuationInterruptedError
from PIL import Image


logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-helium")
FILE_PROCESSING_TIMEOUT_SECONDS = 300
INTERACTION_TIMEOUT_SECONDS = 900
POLL_INTERVAL_SECONDS = 2
FRAME_ANALYSIS_BATCH_SIZE = 4
FRAME_ANALYSIS_MAX_WORKERS = 3
VIDEO_MIME_TYPES = {
    ".avi": "video/x-msvideo",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".mp4": "video/mp4",
}

VIDEO_ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "event_id": {"type": "string"},
                    "event_type": {"type": "string"},
                    "classification": {
                        "type": "string",
                        "enum": ["normal", "alert"],
                    },
                    "object_category": {"type": "string"},
                    "description": {"type": "string"},
                    "first_observed_seconds": {"type": "number"},
                    "last_observed_seconds": {"type": "number"},
                    "estimated_duration_seconds": {"type": "number"},
                    "location_zone": {"type": ["string", "null"]},
                    "observations": {"type": "array", "items": {"type": "string"}},
                    "confidence": {"type": "number"},
                    "supporting_timestamps_seconds": {
                        "type": "array",
                        "items": {"type": "number"},
                    },
                },
                "required": [
                    "event_id",
                    "event_type",
                    "classification",
                    "object_category",
                    "description",
                    "first_observed_seconds",
                    "last_observed_seconds",
                    "estimated_duration_seconds",
                    "location_zone",
                    "observations",
                    "confidence",
                    "supporting_timestamps_seconds",
                ],
            },
        },
    },
    "required": ["summary", "events"],
}


def _video_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return (
        suffix
        if suffix in {".mp4", ".mov", ".avi", ".mkv", ".mpg", ".mpeg"}
        else ".mp4"
    )


def get_video_duration(video_bytes: bytes, filename: str) -> float:
    """Read the video duration without extracting or storing frame descriptions."""
    if not video_bytes:
        raise ValueError("The selected video is empty.")
    suffix = _video_suffix(filename)
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix) as temporary_file:
            temporary_file.write(video_bytes)
            temporary_file.flush()
            capture = cv2.VideoCapture(temporary_file.name)
            if not capture.isOpened():
                capture.release()
                raise ValueError("Could not open this video. Try an MP4, MOV, or AVI file.")

            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            duration_seconds = frame_count / fps if fps and fps > 0 else 0
            capture.release()
    except cv2.error as exc:
        raise ValueError(f"Unable to decode the uploaded video: {exc}") from exc

    if duration_seconds <= 0:
        raise ValueError("Could not determine the video duration or frame rate.")
    return duration_seconds


def regular_sample_offsets(
    duration_seconds: float,
    interval_seconds: float = 10.0,
) -> list[float]:
    """Return regular video offsets before the clip end, including offset zero."""
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("Video duration must be a positive finite number.")
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("Frame sampling interval must be a positive finite number.")
    sample_count = math.ceil(duration_seconds / interval_seconds)
    return [
        round(index * interval_seconds, 3)
        for index in range(sample_count)
    ]


def extract_video_frames(
    video_bytes: bytes,
    filename: str,
    *,
    offsets_seconds: list[float],
) -> list[dict[str, Any]]:
    """Extract JPEG thumbnails at the requested video offsets."""
    if not offsets_seconds:
        return []
    if not video_bytes:
        raise ValueError("The selected video is empty.")
    offsets = sorted({round(float(offset), 3) for offset in offsets_seconds})
    if any(not math.isfinite(offset) or offset < 0 for offset in offsets):
        raise ValueError("Frame timestamps must be non-negative and finite.")

    suffix = _video_suffix(filename)
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix) as temporary_file:
            temporary_file.write(video_bytes)
            temporary_file.flush()
            capture = cv2.VideoCapture(temporary_file.name)
            if not capture.isOpened():
                capture.release()
                raise ValueError("Could not open this video to extract sampled frames.")

            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            duration_seconds = frame_count / fps if fps and fps > 0 else 0
            if duration_seconds <= 0:
                capture.release()
                raise ValueError("Could not determine the video duration or frame rate.")
            if offsets[-1] > duration_seconds:
                capture.release()
                raise ValueError("A sampled frame timestamp is outside the video duration.")

            last_frame_offset = max(0.0, duration_seconds - (1.0 / fps))
            extracted: list[dict[str, Any]] = []
            for offset in offsets:
                capture.set(
                    cv2.CAP_PROP_POS_MSEC,
                    min(offset, last_frame_offset) * 1000,
                )
                ok, bgr_frame = capture.read()
                if not ok:
                    capture.release()
                    raise ValueError(
                        f"Could not read the sampled frame at {offset:.3f} seconds."
                    )
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb_frame)
                image.thumbnail((1280, 1280))
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=82)
                extracted.append(
                    {
                        "offset_seconds": offset,
                        "duration_seconds": round(duration_seconds, 2),
                        "image_bytes": buffer.getvalue(),
                    }
                )
            capture.release()
    except cv2.error as exc:
        raise ValueError(f"Unable to decode the uploaded video: {exc}") from exc
    return extracted


def create_browser_preview(
    video_bytes: bytes,
    filename: str,
    *,
    max_dimension: int = 960,
    target_fps: float = 15.0,
) -> bytes:
    """Return browser-playable MP4 bytes, transcoding unsupported codecs."""
    suffix = Path(filename).suffix.lower()
    if suffix not in {".mp4", ".avi", ".mpg", ".mpeg"}:
        raise ValueError("Video preview supports MP4, AVI, and MPEG files.")
    if max_dimension <= 0 or target_fps <= 0:
        raise ValueError("Preview dimensions and frame rate must be positive.")

    with tempfile.TemporaryDirectory(prefix="drone-preview-") as directory:
        input_path = Path(directory) / f"source{suffix}"
        output_path = Path(directory) / "preview.mp4"
        input_path.write_bytes(video_bytes)
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            capture.release()
            raise ValueError("Could not open this video for preview.")

        if suffix == ".mp4":
            fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
            codec = "".join(chr((fourcc >> (8 * index)) & 0xFF) for index in range(4))
            if codec.lower() in {"avc1", "avc3", "h264"}:
                capture.release()
                return video_bytes

        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or width <= 0 or height <= 0:
            capture.release()
            raise ValueError("Could not read the video dimensions or frame rate.")

        scale = min(1.0, max_dimension / max(width, height))
        preview_width = max(2, int(width * scale) // 2 * 2)
        preview_height = max(2, int(height * scale) // 2 * 2)
        ffmpeg_path = shutil.which("ffmpeg")
        if ffmpeg_path:
            capture.release()
            try:
                return _transcode_preview_with_ffmpeg(
                    ffmpeg_path,
                    input_path,
                    output_path,
                    preview_width=preview_width,
                    preview_height=preview_height,
                    target_fps=min(fps, target_fps),
                )
            except ValueError as exc:
                logger.warning(
                    "FFmpeg preview encoding failed; trying OpenCV: %s",
                    exc,
                )
                capture = cv2.VideoCapture(str(input_path))
                if not capture.isOpened():
                    capture.release()
                    raise ValueError(
                        "Could not reopen this video after FFmpeg preview encoding failed."
                    ) from exc
                output_path.unlink(missing_ok=True)

        frame_step = max(1, math.ceil(fps / target_fps))
        preview_fps = fps / frame_step
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"avc1"),
            preview_fps,
            (preview_width, preview_height),
        )
        if not writer.isOpened():
            capture.release()
            writer.release()
            raise ValueError("This server cannot create a browser-playable video preview.")

        frame_number = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_number % frame_step == 0:
                    if (preview_width, preview_height) != (width, height):
                        frame = cv2.resize(frame, (preview_width, preview_height))
                    writer.write(frame)
                frame_number += 1
        except cv2.error as exc:
            raise ValueError("Could not encode this video preview.") from exc
        finally:
            capture.release()
            writer.release()

        if frame_number == 0 or not output_path.is_file():
            raise ValueError("No readable video frames were found for preview.")
        return output_path.read_bytes()


def _transcode_preview_with_ffmpeg(
    ffmpeg_path: str,
    input_path: Path,
    output_path: Path,
    *,
    preview_width: int,
    preview_height: int,
    target_fps: float,
) -> bytes:
    command = [
        ffmpeg_path,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-vf",
        f"fps={target_fps:g},scale={preview_width}:{preview_height}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output_path.unlink(missing_ok=True)
        raise ValueError("FFmpeg timed out while creating the video preview.") from exc

    if result.returncode != 0 or not output_path.is_file():
        output_path.unlink(missing_ok=True)
        logger.warning("FFmpeg preview error: %s", (result.stderr or "").strip()[:1000])
        raise ValueError("FFmpeg could not create a browser-compatible video preview.")
    return output_path.read_bytes()


def analyze_video(
    video_bytes: bytes,
    filename: str,
    duration_seconds: float,
    api_key: str,
    *,
    file_timeout_seconds: float = FILE_PROCESSING_TIMEOUT_SECONDS,
    interaction_timeout_seconds: float = INTERACTION_TIMEOUT_SECONDS,
    poll_interval_seconds: float = POLL_INTERVAL_SECONDS,
    model_name: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Analyze native video and emit validated events as Gemini streams them."""
    if not video_bytes:
        raise ValueError("The selected video is empty.")
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("Video duration must be a positive finite number.")

    suffix = f".{filename.rsplit('.', 1)[-1]}" if "." in filename else ".mp4"
    suffix = suffix.lower()
    mime_type = VIDEO_MIME_TYPES.get(suffix)
    if mime_type is None:
        raise ValueError("Native video analysis supports MP4, AVI, and MPEG videos.")

    client = genai.Client(api_key=api_key)
    with tempfile.TemporaryDirectory(prefix="drone-video-") as temporary_directory:
        temporary_path = Path(temporary_directory) / f"uploaded-video{suffix}"
        temporary_path.write_bytes(video_bytes)
        if progress_callback:
            progress_callback("Uploading complete video to Gemini Files API...")
        video_file = client.files.upload(
            file=str(temporary_path),
            config={"mime_type": mime_type, "display_name": Path(filename).name},
        )
    if not video_file.name:
        raise ValueError("Gemini did not return an uploaded video file name.")
    try:
        video_file = _wait_for_file(
            client,
            video_file,
            timeout_seconds=file_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            progress_callback=progress_callback,
        )
        if progress_callback:
            progress_callback("Gemini is analyzing video events and timestamps...")
        output_text = _create_video_interaction(
            client,
            video_file,
            duration_seconds=duration_seconds,
            timeout_seconds=interaction_timeout_seconds,
            model_name=model_name or MODEL_NAME,
            fallback_mime_type=mime_type,
            progress_callback=progress_callback,
            event_callback=event_callback,
        )
        if not output_text:
            raise ValueError("Gemini returned no native video analysis.")

        return parse_video_analysis(output_text, duration_seconds)
    finally:
        client.files.delete(name=video_file.name)


def _wait_for_file(
    client: Any,
    uploaded_file: Any,
    *,
    timeout_seconds: float,
    poll_interval_seconds: float,
    progress_callback: Callable[[str], None] | None,
) -> Any:
    if not uploaded_file.name:
        raise ValueError("Gemini did not return an uploaded video file name.")
    deadline = time.monotonic() + timeout_seconds
    current_file = uploaded_file
    while True:
        state = _file_state(current_file)
        if state == "ACTIVE":
            return current_file
        if state in {"FAILED", "CANCELLED"}:
            raise ValueError(f"Gemini video processing failed with state {state}.")
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Gemini video processing did not finish within {timeout_seconds:g} seconds."
            )
        if progress_callback:
            progress_callback("Waiting for Gemini to finish processing the uploaded video...")
        time.sleep(poll_interval_seconds)
        current_file = client.files.get(name=uploaded_file.name)


def _file_state(video_file: Any) -> str:
    state = getattr(video_file, "state", None)
    return str(getattr(state, "name", state) or "PROCESSING").upper()


def _create_video_interaction(
    client: Any,
    video_file: Any,
    *,
    duration_seconds: float,
    timeout_seconds: float,
    model_name: str,
    fallback_mime_type: str,
    progress_callback: Callable[[str], None] | None,
    event_callback: Callable[[dict[str, Any]], None] | None,
) -> str:
    prompt = (
        "Review the complete property-surveillance video and return distinct, "
        "visually supported activity events, including routine activity when it "
        "provides useful context. Return an empty events array when no distinct "
        "activity is visible; do not describe quiet frames or produce per-frame "
        "observations. Also return a one-sentence summary of the entire video, "
        "including normal context and notable visible activity, not just the "
        "alert events. The decoded clip duration is "
        f"{duration_seconds:.3f} seconds. Every returned timestamp must be clip-relative "
        f"and between 0 and {duration_seconds:.3f} seconds inclusive. Report only what "
        "is visible; "
        "do not identify people, infer intent, or claim identity tracking without clear "
        "visual evidence. Identify a person or vehicle entering/leaving only when a "
        "visible property boundary or access point supports that description; describe "
        "vehicles stopping near gates, sustained stationary presence, repeated activity "
        "at the same identifiable zone, and objects appearing/disappearing when visible. "
        "A gap between observations does not prove continuous presence or movement. "
        "Use null when a property zone cannot be identified. Inspect the whole "
        "timeline for distinct incidents, including abuse, arrest, burglary, arson, "
        "assault, explosion, fighting, road accidents, robbery, shooting, "
        "shoplifting, stealing, and vandalism. Use "
        "these labels only when their defining action is directly visible: examples "
        "include forced entry or visible property-taking for burglary/robbery, a "
        "person visibly starting a fire for arson, physical striking or fighting "
        "for assault/fighting/abuse, a visible blast for explosion, a visible "
        "vehicle collision for road accident, a visible weapon discharge for "
        "shooting, and clear restraint by identifiable authorities for arrest. "
        "For shoplifting or stealing, describe visible concealment or removal of "
        "property; do not assume payment or ownership status. For vandalism, require "
        "visible property damage caused by a person. "
        "A fire, carried object, argument, person on the ground, or contact between "
        "people alone does not establish those labels. If the legal or behavioral "
        "interpretation is uncertain, describe only visible actions. "
        "Never infer criminal intent, unlawfulness, relationships, or identity. "
        "Return events with event_type as a concise free-text activity label "
        "describing the visible action (for example, 'car stops near gate' or "
        "'person walks away'); do not restrict it to a fixed category list. "
        "object_category, concise description, "
        "first/last observed offsets in seconds, estimated visible duration in seconds, "
        "location_zone, evidence observations, confidence 0..1, and supporting video "
        "offsets in seconds. Estimated duration must not exceed the interval between "
        "the first and last observed timestamps; do not count gaps as continuous "
        "activity. Provide one to three supporting timestamps per event. "
        "Classify every event as either normal or alert. Use alert only for a "
        "clearly visible, security-relevant incident, including the directly "
        "observed actions above, crossing into a clearly identifiable restricted "
        "property area, a vehicle stopping or remaining at an identifiable entrance, "
        "or repeated activity visibly concentrated at an access point. Use normal "
        "for routine movement, mere "
        "presence, ambiguous behavior, or when the boundary/entrance is not "
        "visibly identifiable. Do not infer loitering from gaps between observations, "
        "criminal intent, or threat from appearance. Do not use simulated telemetry, "
        "altitude, sector labels, or inferred time of day to determine classification. "
        "Do not invent events or evidence to fill the response."
    )
    response = client.interactions.create(
        model=model_name,
        input=[
            {
                "type": "video",
                "uri": video_file.uri,
                "mime_type": video_file.mime_type or fallback_mime_type,
                "processing": "auto",
            },
            {"type": "text", "text": prompt},
        ],
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": VIDEO_ANALYSIS_SCHEMA,
        },
        background=False,
        store=True,
        stream=True,
        timeout=timeout_seconds,
    )
    interaction_ids: list[str] = []
    seen_interaction_ids: set[str] = set()
    output_fragments: list[str] = []
    streamed_events: list[dict[str, Any]] = []
    emitted_event_ids: set[str] = set()
    incremental_parser = _IncrementalEventParser()
    completion_status = ""
    completion_errors: Any = None
    try:
        if progress_callback:
            progress_callback("Gemini is streaming video events...")
        for event in response:
            event_type = _stream_field(event, "event_type")
            interaction = _stream_field(event, "interaction")
            interaction_id = _stream_field(interaction, "id")
            if interaction_id and interaction_id not in seen_interaction_ids:
                interaction_ids.append(interaction_id)
                seen_interaction_ids.add(interaction_id)

            if event_type == "step.delta":
                delta = _stream_field(event, "delta")
                if _stream_field(delta, "type") == "text":
                    fragment = _stream_field(delta, "text")
                    if isinstance(fragment, str):
                        output_fragments.append(fragment)
                        for streamed_event in incremental_parser.feed(fragment):
                            streamed_events.append(streamed_event)
                            if event_callback:
                                partial_analysis = parse_video_analysis(
                                    json.dumps(
                                        {
                                            "summary": "Video analysis is in progress.",
                                            "events": streamed_events,
                                        }
                                    ),
                                    duration_seconds,
                                )
                                for normalized_event in partial_analysis["events"]:
                                    event_id = normalized_event["event_id"]
                                    if event_id not in emitted_event_ids:
                                        event_callback(normalized_event)
                                        emitted_event_ids.add(event_id)
            elif event_type == "interaction.status_update":
                status = _stream_field(event, "status")
                if progress_callback and status:
                    progress_callback(f"Gemini video analysis status: {status}")
            elif event_type == "interaction.completed":
                status = _stream_field(interaction, "status")
                completion_status = str(
                    getattr(status, "name", status) or ""
                ).lower()
                completion_errors = _stream_field(interaction, "errors")
            elif event_type == "error":
                error = _stream_field(event, "error")
                raise ValueError(f"Gemini video analysis stream failed: {error}")

        if completion_status not in {"completed", "succeeded"}:
            details = f": {completion_errors}" if completion_errors else ""
            raise ValueError(
                "Gemini video analysis ended with status "
                f"{completion_status or 'unknown'}{details}."
            )
        return "".join(output_fragments)
    except ContinuationInterruptedError as exc:
        for interaction_id in exc.continuation_ids:
            if interaction_id not in seen_interaction_ids:
                interaction_ids.append(interaction_id)
                seen_interaction_ids.add(interaction_id)
        raise
    finally:
        close_stream = getattr(response, "close", None)
        if callable(close_stream):
            close_stream()
        for interaction_id in interaction_ids:
            client.interactions.delete(id=interaction_id)


def _stream_field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


class _IncrementalEventParser:
    def __init__(self) -> None:
        self.buffer = ""
        self.position: int | None = None
        self.finished = False
        self.decoder = json.JSONDecoder()

    def feed(self, fragment: str) -> list[dict[str, Any]]:
        self.buffer += fragment
        if self.finished:
            return []
        if self.position is None:
            self.position = self._find_events_array()
            if self.position is None:
                return []

        parsed_events: list[dict[str, Any]] = []
        while self.position < len(self.buffer):
            while self.position < len(self.buffer) and (
                self.buffer[self.position].isspace()
                or self.buffer[self.position] == ","
            ):
                self.position += 1
            if self.position >= len(self.buffer):
                break
            if self.buffer[self.position] == "]":
                self.finished = True
                break
            try:
                event, end = self.decoder.raw_decode(self.buffer, self.position)
            except json.JSONDecodeError:
                break
            if not isinstance(event, dict):
                raise ValueError("Gemini streamed a non-object video event.")
            parsed_events.append(event)
            self.position = end
        return parsed_events

    def _find_events_array(self) -> int | None:
        index = 0
        while index < len(self.buffer):
            if self.buffer[index] != '"':
                index += 1
                continue
            try:
                key, end = self.decoder.raw_decode(self.buffer, index)
            except json.JSONDecodeError:
                return None
            if key == "events":
                cursor = end
                while cursor < len(self.buffer) and self.buffer[cursor].isspace():
                    cursor += 1
                if cursor == len(self.buffer):
                    return None
                if self.buffer[cursor] == ":":
                    cursor += 1
                    while cursor < len(self.buffer) and self.buffer[cursor].isspace():
                        cursor += 1
                    if cursor == len(self.buffer):
                        return None
                    if self.buffer[cursor] == "[":
                        return cursor + 1
            index = end
        return None


def parse_video_analysis(output_text: str, duration_seconds: float) -> dict[str, Any]:
    """Validate and normalize Gemini's structured temporal analysis."""
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("Video duration must be a positive finite number.")
    result = json.loads(_strip_json_fence(output_text))
    if not isinstance(result, dict):
        raise ValueError("Gemini video analysis must be a JSON object.")
    events = result.get("events")
    if not isinstance(events, list):
        raise ValueError("Gemini video analysis is missing its events list.")
    summary = result.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Gemini video analysis is missing its video summary.")

    normalized_events: list[dict[str, Any]] = []
    event_ids: set[str] = set()
    analysis_warnings: list[str] = []
    for index, event in enumerate(events, start=1):
        if not isinstance(event, dict):
            raise ValueError(f"Gemini returned invalid data for event {index}.")
        raw_event_id = event.get("event_id", "")
        event_label = (
            raw_event_id.strip()
            if isinstance(raw_event_id, str) and raw_event_id.strip()
            else f"event {index}"
        )
        try:
            start = _valid_offset(
                event.get("first_observed_seconds"),
                duration_seconds,
                f"first observed offset for event {index}",
            )
            end = _valid_offset(
                event.get("last_observed_seconds"),
                duration_seconds,
                f"last observed offset for event {index}",
            )
            supporting_offsets = _number_list(
                event.get("supporting_timestamps_seconds"),
                f"supporting timestamps for event {index}",
            )
            if not supporting_offsets:
                raise ValueError(
                    f"Gemini returned no supporting timestamps for event {index}."
                )
            supporting_offsets = [
                _valid_offset(
                    value,
                    duration_seconds,
                    f"supporting timestamp {support_index} for event {index}",
                )
                for support_index, value in enumerate(supporting_offsets, start=1)
            ]
        except _VideoTimestampOutOfRange:
            continue
        if end < start:
            raise ValueError(f"Gemini returned reversed timestamps for event {index}.")
        event_description = event.get("description")
        object_category = event.get("object_category")
        event_type = event.get("event_type")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (event_description, object_category, event_type)
        ):
            raise ValueError(f"Gemini omitted the description or object for event {index}.")
        event_description = event_description.strip()
        object_category = object_category.strip()
        event_type = event_type.strip()
        raw_classification = event.get("classification")
        classification = (
            raw_classification.strip().lower()
            if isinstance(raw_classification, str)
            else ""
        )
        if classification not in {"normal", "alert"}:
            analysis_warnings.append(
                f"{event_label} had no valid normal/alert classification; treated as normal."
            )
            classification = "normal"
        event_id = (
            raw_event_id.strip()
            if isinstance(raw_event_id, str) and raw_event_id.strip()
            else f"EVENT-{index:03}"
        )
        if event_id in event_ids:
            raise ValueError(f"Gemini returned duplicate event ID {event_id}.")
        event_ids.add(event_id)
        event_observations = _string_list(
            event.get("observations"), f"observations for event {index}"
        )
        location_zone = event.get("location_zone")
        if "location_zone" not in event or (
            location_zone is not None and not isinstance(location_zone, str)
        ):
            raise ValueError(f"Gemini returned an invalid location for event {index}.")
        duration_estimate = _required_number(
            event.get("estimated_duration_seconds"),
            f"estimated duration for event {index}",
        )
        if duration_estimate < 0:
            raise ValueError(
                f"Gemini returned an impossible duration for event {index}."
            )
        observed_interval = end - start
        if duration_estimate > observed_interval:
            duration_estimate = observed_interval
        normalized_events.append(
            {
                "event_id": event_id,
                "event_type": event_type,
                "classification": classification,
                "object_category": object_category,
                "description": event_description,
                "first_observed_timestamp": _format_video_offset(start),
                "last_observed_timestamp": _format_video_offset(end),
                "estimated_duration_seconds": duration_estimate,
                "location_zone": (
                    location_zone.strip()
                    if location_zone and location_zone.strip()
                    else None
                ),
                "observations": event_observations,
                "confidence": _confidence(event.get("confidence")),
                "supporting_timestamps": [
                    _format_video_offset(value)
                    for value in supporting_offsets
                ],
                "supporting_offsets_seconds": supporting_offsets,
                "first_observed_offset_seconds": start,
                "last_observed_offset_seconds": end,
            }
        )
    result: dict[str, Any] = {
        "summary": summary.strip(),
        "events": normalized_events,
    }
    if analysis_warnings:
        result["warnings"] = analysis_warnings
    return result


def create_indexed_frames(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build searchable frame rows from regular, timestamped visual observations."""
    indexed: list[dict[str, Any]] = []
    for sample in sorted(
        observations, key=lambda item: float(item["offset_seconds"])
    ):
        offset = float(sample["offset_seconds"])
        indexed.append(
            {
                "frame_id": f"FRAME-{len(indexed) + 1:03}",
                "timestamp": sample.get("timestamp", ""),
                "video_timestamp": _format_video_timestamp(
                    sample.get("video_timestamp") or _format_video_offset(offset)
                ),
                "offset_seconds": offset,
                "location": "Docked camera",
                "visual_location": sample.get("visual_location", "Not identified"),
                "altitude_m": sample.get("altitude_m"),
                "description": sample.get("description", ""),
                "objects": sample.get("objects", []),
                "activity": sample.get("activity", "observed"),
                "confidence": sample.get("confidence"),
                "source": "Gemini interval sample",
                "event_ids": sample.get("event_ids", []),
                "thumbnail": sample.get("thumbnail", sample.get("image_bytes")),
            }
        )
    return indexed


def associate_events_to_frames(
    events: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    *,
    tolerance_seconds: float = 2.0,
) -> list[dict[str, Any]]:
    """Attach event IDs to timestamp-near frames without asserting object identity."""
    associated: list[dict[str, Any]] = []
    for frame in frames:
        offset = float(frame.get("offset_seconds", 0.0))
        event_ids = set(frame.get("event_ids", []))
        for event in events:
            start = float(event["first_observed_offset_seconds"])
            end = float(event["last_observed_offset_seconds"])
            supporting_offsets = [
                _video_offset_seconds(timestamp)
                for timestamp in event.get("supporting_timestamps", [])
            ]
            if (
                start - tolerance_seconds <= offset <= end + tolerance_seconds
                or any(abs(offset - value) <= tolerance_seconds for value in supporting_offsets)
            ):
                event_ids.add(event["event_id"])
        associated.append({**frame, "event_ids": sorted(event_ids)})
    return associated


def correlate_events_with_telemetry(
    events: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    *,
    max_nearest_frame_distance_seconds: float = 5.0,
) -> list[dict[str, Any]]:
    """Add an explicitly simulated telemetry context aligned by clip offsets."""
    simulation_start = None
    if frames:
        first_frame = min(
            frames, key=lambda frame: float(frame.get("offset_seconds", 0.0))
        )
        simulation_start = datetime.fromisoformat(first_frame["timestamp"]) - timedelta(
            seconds=float(first_frame.get("offset_seconds", 0.0))
        )
    correlated: list[dict[str, Any]] = []
    for event in events:
        start = float(event["first_observed_offset_seconds"])
        end = float(event["last_observed_offset_seconds"])
        matching = [
            frame
            for frame in frames
            if start <= float(frame.get("offset_seconds", -1.0)) <= end
        ]
        if not matching:
            nearest_frame = (
                min(
                    frames,
                    key=lambda frame: abs(
                        float(frame.get("offset_seconds", 0.0)) - start
                    ),
                )
                if frames
                else None
            )
            if (
                nearest_frame
                and abs(float(nearest_frame.get("offset_seconds", 0.0)) - start)
                <= max_nearest_frame_distance_seconds
            ):
                matching = [nearest_frame]
        telemetry = [
            {
                "clip_offset_seconds": frame.get("offset_seconds"),
                "simulated_timestamp": frame.get("timestamp"),
                "simulated_location": frame.get("location"),
                "simulated_altitude_m": frame.get("altitude_m"),
                "simulated_position_x_m": frame.get("position_x_m"),
                "simulated_position_y_m": frame.get("position_y_m"),
                "source": "Simulated",
            }
            for frame in matching
        ]
        associated_frame_ids = [
            frame["frame_id"]
            for frame in frames
            if event["event_id"] in frame.get("event_ids", [])
        ]
        correlated.append(
            {
                **event,
                "simulated_telemetry": telemetry,
                "simulated_start_timestamp": (
                    (
                        simulation_start + timedelta(seconds=start)
                    ).isoformat(timespec="milliseconds")
                    if simulation_start
                    else None
                ),
                "simulated_end_timestamp": (
                    (
                        simulation_start + timedelta(seconds=end)
                    ).isoformat(timespec="milliseconds")
                    if simulation_start
                    else None
                ),
                "associated_frame_ids": associated_frame_ids,
                "telemetry_note": (
                    "Fixed-camera timestamps, position, and altitude are illustrative "
                    "simulations aligned by clip offset, not visual observations or "
                    "measured data."
                ),
            }
        )
    return correlated


def _valid_offset(
    value: Any,
    duration_seconds: float,
    label: str = "video timestamp",
) -> float:
    number = _required_number(value, label)
    if not math.isfinite(number) or number < 0 or number > duration_seconds + 1.0:
        raise _VideoTimestampOutOfRange(
            f"Gemini returned {label}={number:g}s outside the video duration "
            f"({duration_seconds:g}s)."
        )
    return min(number, duration_seconds)


class _VideoTimestampOutOfRange(ValueError):
    pass


def _confidence(value: Any) -> float:
    confidence = _required_number(value, "confidence")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Gemini returned a confidence outside the 0..1 range.")
    return confidence


def _required_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Gemini returned an invalid {label}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Gemini returned a non-finite {label}.")
    return number


def _string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"Gemini returned an invalid {label} list.")
    if any(not isinstance(item, str) for item in value):
        raise ValueError(f"Gemini returned a non-text value in {label}.")
    return [item.strip() for item in value if item.strip()]


def _number_list(value: Any, label: str) -> list[float]:
    if not isinstance(value, list):
        raise ValueError(f"Gemini returned an invalid {label} list.")
    return [_required_number(item, label) for item in value]


def _format_video_offset(offset_seconds: float) -> str:
    total_seconds = int(max(0.0, offset_seconds))
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes:02}:{seconds:02}"


def _video_offset_seconds(timestamp: str) -> float:
    parts = timestamp.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    raise ValueError(f"Invalid video timestamp: {timestamp}")


def _format_video_timestamp(timestamp: Any) -> str:
    if not isinstance(timestamp, str) or not timestamp:
        return "unknown"
    if timestamp == "unknown":
        return timestamp
    return _format_video_offset(_video_offset_seconds(timestamp))


def _frame_video_timestamp(frame: dict[str, Any]) -> str:
    timestamp = frame.get("video_timestamp")
    if not timestamp:
        timestamp = frame.get("timestamp", "")[11:19]
    return _format_video_timestamp(timestamp)


def _normalize_video_timecodes(text: str) -> str:
    def format_timecode(match: re.Match[str]) -> str:
        hours, minutes, seconds = match.groups()
        total_minutes = int(minutes) + int(hours or 0) * 60
        return f"{total_minutes:02}:{seconds}"

    return re.sub(
        r"(?<![\wT:])(?:(\d+):)?(\d{2}):(\d{2})(?:\.\d+)?(?![\d:])",
        format_timecode,
        text,
    )


def _concise_frame_description(description: str, *, max_words: int = 18) -> str:
    first_sentence = re.split(r"(?<=[.!?])\s+", description.strip(), maxsplit=1)[0]
    words = first_sentence.split()
    if len(words) <= max_words:
        return first_sentence
    return f"{' '.join(words[:max_words]).rstrip('.,;:')}…"


def analyze_sampled_frames(
    sampled_frames: list[dict[str, Any]],
    api_key: str,
    *,
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    """Analyze small image batches concurrently and preserve timestamp order."""
    if not sampled_frames:
        return []

    prompt = (
        "Analyze timestamped samples from a fixed security camera. For each image, "
        "return one observation in the same order with keys description, objects "
        "(short labels), activity (short label), and confidence (0 to 1). The "
        "description must be one concise sentence of at most 18 words, unique to "
        "what is most visually notable in that image. Focus on visible people, "
        "vehicles, actions, or meaningful changes; omit repeated scene-setting and "
        "unchanged background items. If nothing notable changes, state the visible "
        "status briefly. Treat each image as a point-in-time sample: do not infer "
        "identity, intent, movement between samples, or details not visible. Do not "
        "add lengthy uncertainty explanations."
    )
    batches = [
        (start, sampled_frames[start : start + FRAME_ANALYSIS_BATCH_SIZE])
        for start in range(0, len(sampled_frames), FRAME_ANALYSIS_BATCH_SIZE)
    ]
    logger.info(
        "Frame-index Gemini analysis started: %d samples, %d batches, up to %d concurrent requests.",
        len(sampled_frames),
        len(batches),
        min(FRAME_ANALYSIS_MAX_WORKERS, len(batches)),
    )
    with ThreadPoolExecutor(
        max_workers=min(FRAME_ANALYSIS_MAX_WORKERS, len(batches))
    ) as executor:
        results = list(
            executor.map(
                lambda batch: _analyze_sampled_frame_batch(
                    batch[1],
                    batch[0],
                    api_key,
                    model_name or MODEL_NAME,
                    prompt,
                ),
                batches,
            )
        )
    observations = [frame for batch in results for frame in batch]
    logger.info(
        "Frame-index Gemini analysis completed: %d sample observations.",
        len(observations),
    )
    return observations


def _analyze_sampled_frame_batch(
    sampled_frames: list[dict[str, Any]],
    starting_index: int,
    api_key: str,
    model_name: str,
    prompt: str,
) -> list[dict[str, Any]]:
    batch_number = starting_index // FRAME_ANALYSIS_BATCH_SIZE + 1
    started_at = time.monotonic()
    logger.info(
        "Frame-index Gemini batch %d started: %d samples (samples %d-%d).",
        batch_number,
        len(sampled_frames),
        starting_index + 1,
        starting_index + len(sampled_frames),
    )
    client = genai.Client(api_key=api_key)
    interaction_input: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for index, frame in enumerate(sampled_frames, start=starting_index + 1):
        interaction_input.extend(
            [
                {
                    "type": "text",
                    "text": (
                        f"Frame {index}, video offset "
                        f"{frame['offset_seconds']:.1f} seconds:"
                    ),
                },
                {
                    "type": "image",
                    "data": base64.b64encode(frame["image_bytes"]).decode("ascii"),
                    "mime_type": "image/jpeg",
                },
            ]
        )

    response = client.interactions.create(
        model=model_name,
        input=interaction_input,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": {
                "type": "object",
                "properties": {
                    "observations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "description": {"type": "string"},
                                "objects": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "activity": {"type": "string"},
                                "confidence": {"type": "number"},
                            },
                            "required": [
                                "description",
                                "objects",
                                "activity",
                                "confidence",
                            ],
                        },
                    }
                },
                "required": ["observations"],
            },
        },
        store=False,
    )
    if not response.output_text:
        raise ValueError("Gemini returned no frame analysis.")
    result = json.loads(_strip_json_fence(response.output_text))
    if isinstance(result, dict):
        result = result.get("observations")
    if not isinstance(result, list) or len(result) != len(sampled_frames):
        raise ValueError(
            "Gemini returned an unexpected number of frame observations. Please retry."
        )

    normalized: list[dict[str, Any]] = []
    for index, (observation, sampled) in enumerate(
        zip(result, sampled_frames), start=starting_index + 1
    ):
        if not isinstance(observation, dict):
            raise ValueError(f"Gemini returned invalid data for frame {index}.")
        objects = observation.get("objects", [])
        if not isinstance(objects, list):
            objects = []
        description = observation.get("description")
        if not isinstance(description, str) or not description.strip():
            description = "No clear visual description returned."
        description = _concise_frame_description(description.strip())
        activity = observation.get("activity")
        if not isinstance(activity, str) or not activity.strip():
            activity = "observed"
        confidence = observation.get("confidence", 0.0)
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = 0.0
        normalized.append(
            {
                "frame_id": f"UPLOAD-{index:03}",
                "timestamp": "",
                "video_timestamp": _format_video_offset(
                    float(sampled["offset_seconds"])
                ),
                "location": "Video frame",
                "altitude_m": None,
                "description": description.strip(),
                "objects": [
                    item.strip()
                    for item in objects
                    if isinstance(item, str) and item.strip()
                ],
                "activity": activity.strip(),
                "confidence": confidence,
                "source": "Gemini interval sample",
                "thumbnail": sampled["image_bytes"],
                "offset_seconds": sampled["offset_seconds"],
            }
        )
    logger.info(
        "Frame-index Gemini batch %d completed in %.1f seconds.",
        batch_number,
        time.monotonic() - started_at,
    )
    return normalized


def summarize_observations(
    frames: list[dict[str, Any]],
    api_key: str,
    *,
    events: list[dict[str, Any]] | None = None,
    model_name: str | None = None,
) -> str:
    """Summarize indexed frames and native-video temporal events."""
    client = genai.Client(api_key=api_key)
    context = "\n".join(
        f"{_frame_video_timestamp(frame)} | {frame.get('description', '')}"
        for frame in frames
    )
    event_context = "\n".join(
        f"{_format_video_timestamp(event.get('first_observed_timestamp'))}–"
        f"{_format_video_timestamp(event.get('last_observed_timestamp'))} | "
        f"{event.get('classification', 'normal')} | "
        f"{event.get('object_category')} | {event.get('description')}"
        for event in events or []
    )
    response = client.interactions.create(
        model=model_name or MODEL_NAME,
        input=(
            "Write exactly one concise sentence summarizing this native-video "
            "analysis and its timestamped indexed observations. Format video times "
            "as MM:SS without milliseconds. State only what the evidence supports; "
            "do not identify people or infer intent.\n\n"
            f"Temporal events:\n{event_context or 'None identified'}\n\n"
            f"Indexed observations:\n{context}"
        ),
        store=False,
    )
    if not response.output_text:
        raise ValueError("Gemini returned no summary.")
    return _normalize_video_timecodes(response.output_text.strip())


def answer_with_context(
    question: str,
    frames: list[dict[str, Any]],
    api_key: str,
    *,
    events: list[dict[str, Any]] | None = None,
    model_name: str | None = None,
) -> str:
    """Answer a follow-up using indexed observations and temporal events."""
    client = genai.Client(api_key=api_key)
    context = "\n".join(
        f"Sample {frame.get('frame_id', 'unknown')} at video offset "
        f"{_frame_video_timestamp(frame)} | "
        f"Objects: {', '.join(frame.get('objects', [])) or 'none'} | "
        f"Visual zone: {frame.get('visual_location', 'unknown')} | "
        f"Simulated telemetry: {frame.get('altitude_m', 'unknown')} m, "
        f"local position {frame.get('position_x_m', 'unknown')} m east / "
        f"{frame.get('position_y_m', 'unknown')} m north | "
        f"{frame.get('description', '')}"
        for frame in frames
    )
    event_context = "\n".join(
        f"{_format_video_timestamp(event.get('first_observed_timestamp'))}–"
        f"{_format_video_timestamp(event.get('last_observed_timestamp'))} | "
        f"{event.get('classification', 'normal')} | "
        f"{event.get('object_category')} | {event.get('description')} | "
        f"Confidence: {event.get('confidence')} | "
        "Simulated telemetry only: "
        f"{event.get('simulated_telemetry', [])}"
        for event in events or []
    )
    response = client.interactions.create(
        model=model_name or MODEL_NAME,
        input=(
            "You are a concise video analyst. Answer only what the user asks, "
            "using only the timestamped frame-index observations and temporal "
            "events below. Treat each sampled frame as a point-in-time observation. "
            "Do not infer presence, absence, movement, or activity at unsampled "
            "moments or between samples. Use an event interval only as returned; "
            "do not claim more precision than the indexed records provide. Keep the "
            "answer direct and brief. Do not add unsolicited caveats, unknowns, "
            "confidence scores, normal/alert labels, simulated telemetry, unrelated "
            "events or time ranges, or explanations of the analysis process. Include "
            "those details only if asked or needed to avoid a false claim. Format "
            "video times as MM:SS without milliseconds. For time questions, list "
            "only the relevant event time or interval; do not imply "
            "continuous activity between supporting observations. If the records "
            "do not specify the requested fact, say briefly: Not specified. "
            "Do not identify people or infer intent.\n\n"
            f"Temporal events:\n{event_context or 'None'}\n\n"
            f"Indexed observations:\n{context}\n\nQuestion: {question}"
        ),
        store=False,
    )
    if not response.output_text:
        raise ValueError("Gemini returned no answer.")
    return _normalize_video_timecodes(response.output_text.strip())


def deterministic_answer(question: str, frames: list[dict[str, Any]]) -> str:
    """Provide basic evidence-based answers when Gemini is not configured."""
    object_counts: dict[str, int] = {}
    for frame in frames:
        for item in frame.get("objects", []):
            key = str(item)
            object_counts[key] = object_counts.get(key, 0) + 1
    if not object_counts:
        return "No objects are indexed in the current observations."
    listing = ", ".join(
        f"{name} ({count} frame{'s' if count != 1 else ''})"
        for name, count in sorted(object_counts.items(), key=lambda item: item[0].lower())
    )
    if re.search(r"\b(objects?|vehicles?|people|persons?)\b", question, re.IGNORECASE):
        return f"Indexed observations include: {listing}."
    return (
        f"I can answer basic object-count questions without Gemini. "
        f"Indexed observations include: {listing}."
    )


def _strip_json_fence(text: str) -> str:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value)
    return value
