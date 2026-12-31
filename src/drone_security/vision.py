"""Native Gemini video analysis, frame indexing, and grounded analyst responses."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import tempfile
import time
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import cv2
from google import genai
from PIL import Image


MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FILE_PROCESSING_TIMEOUT_SECONDS = 300
INTERACTION_TIMEOUT_SECONDS = 900
POLL_INTERVAL_SECONDS = 2

VIDEO_ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "event_id": {"type": "string"},
                    "event_type": {"type": "string"},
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
        "frame_observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_seconds": {"type": "number"},
                    "description": {"type": "string"},
                    "objects": {"type": "array", "items": {"type": "string"}},
                    "activity": {"type": "string"},
                    "confidence": {"type": "number"},
                    "event_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "timestamp_seconds",
                    "description",
                    "objects",
                    "activity",
                    "confidence",
                    "event_ids",
                ],
            },
        },
    },
    "required": ["events", "frame_observations"],
}


def extract_video_frames(
    video_bytes: bytes,
    filename: str,
    *,
    sample_every_seconds: float = 2.0,
    max_frames: int = 12,
) -> list[dict[str, Any]]:
    """Sample a video at regular intervals and return JPEG frames with offsets."""
    suffix = f".{filename.rsplit('.', 1)[-1]}" if "." in filename else ".mp4"
    if suffix not in {".mp4", ".mov", ".avi", ".mkv"}:
        suffix = ".mp4"
    if sample_every_seconds <= 0 or max_frames <= 0:
        raise ValueError("Sampling interval and maximum frame count must be positive.")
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
            if duration_seconds <= 0:
                capture.release()
                raise ValueError("Could not determine the video duration or frame rate.")

            sample_count = min(
                max_frames,
                max(1, math.ceil(duration_seconds / sample_every_seconds)),
            )
            last_offset = max(0.0, duration_seconds - (1.0 / fps))
            offsets = (
                [0.0]
                if sample_count == 1
                else [
                    last_offset * index / (sample_count - 1)
                    for index in range(sample_count)
                ]
            )

            sampled: list[dict[str, Any]] = []
            for offset in offsets:
                capture.set(cv2.CAP_PROP_POS_MSEC, offset * 1000)
                ok, bgr_frame = capture.read()
                if not ok:
                    continue
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb_frame)
                image.thumbnail((1280, 1280))
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=82)
                sampled.append(
                    {
                        "offset_seconds": round(offset, 2),
                        "duration_seconds": round(duration_seconds, 2),
                        "image_bytes": buffer.getvalue(),
                    }
                )
            capture.release()
    except cv2.error as exc:
        raise ValueError(f"Unable to decode the uploaded video: {exc}") from exc

    if not sampled:
        raise ValueError("No readable frames were found in this video.")
    return sampled


def analyze_video(
    video_bytes: bytes,
    filename: str,
    sampled_frames: list[dict[str, Any]],
    api_key: str,
    *,
    file_timeout_seconds: float = FILE_PROCESSING_TIMEOUT_SECONDS,
    interaction_timeout_seconds: float = INTERACTION_TIMEOUT_SECONDS,
    poll_interval_seconds: float = POLL_INTERVAL_SECONDS,
    model_name: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Upload and analyze the complete video with Gemini's native video input."""
    if not video_bytes:
        raise ValueError("The selected video is empty.")
    if not sampled_frames:
        raise ValueError("At least one timestamped frame is required for indexing.")

    client = genai.Client(api_key=api_key)
    suffix = f".{filename.rsplit('.', 1)[-1]}" if "." in filename else ".mp4"
    if suffix.lower() != ".mp4":
        raise ValueError("Native video analysis currently accepts MP4 uploads only.")

    with tempfile.TemporaryDirectory(prefix="drone-video-") as temporary_directory:
        temporary_path = Path(temporary_directory) / "uploaded-video.mp4"
        temporary_path.write_bytes(video_bytes)
        if progress_callback:
            progress_callback("Uploading complete video to Gemini Files API...")
        video_file = client.files.upload(
            file=str(temporary_path),
            config={"mime_type": "video/mp4", "display_name": Path(filename).name},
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
        response = _create_video_interaction(
            client,
            video_file,
            sampled_frames,
            timeout_seconds=interaction_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            model_name=model_name or MODEL_NAME,
            progress_callback=progress_callback,
        )
        if not response.output_text:
            raise ValueError("Gemini returned no native video analysis.")

        duration_seconds = max(
            float(frame.get("duration_seconds", 0.0)) for frame in sampled_frames
        )
        result = parse_video_analysis(response.output_text, duration_seconds)
        result["frame_observations"] = _align_frame_observations(
            result["frame_observations"], sampled_frames
        )
        return result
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
    sampled_frames: list[dict[str, Any]],
    *,
    timeout_seconds: float,
    poll_interval_seconds: float,
    model_name: str,
    progress_callback: Callable[[str], None] | None,
) -> Any:
    offsets = [float(frame["offset_seconds"]) for frame in sampled_frames]
    prompt = (
        "Review the complete property-surveillance video. Report only what is visible; "
        "do not identify people, infer intent, or claim identity tracking without clear "
        "visual evidence. Identify a person or vehicle entering/leaving only when a "
        "visible property boundary or access point supports that description; describe "
        "vehicles stopping near gates, sustained stationary presence, repeated activity "
        "at the same identifiable zone, and objects appearing/disappearing when visible. "
        "A gap between observations does not prove continuous presence or movement. "
        "Use null when a property zone cannot be identified. Return events with "
        "event_type (entry, vehicle_stop, stationary_presence, departure, "
        "repeated_activity, appearing_disappearing, or other), object_category, concise description, "
        "first/last observed offsets in seconds, estimated visible duration in seconds, "
        "location_zone, evidence observations, confidence 0..1, and supporting video "
        "offsets in seconds. Return exactly one frame_observations item per requested "
        "offset, in the same order, describing visible facts at that timestamp and "
        "listing event IDs only when the association is directly supported. Do not "
        "invent facts to fill an item. Frame offsets: "
        f"{json.dumps(offsets)}."
    )
    response = client.interactions.create(
        model=model_name,
        input=[
            {
                "type": "video",
                "uri": video_file.uri,
                "mime_type": video_file.mime_type or "video/mp4",
                "processing": "auto",
            },
            {"type": "text", "text": prompt},
        ],
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": VIDEO_ANALYSIS_SCHEMA,
        },
        background=True,
        store=True,
    )
    interaction_id = getattr(response, "id", None)
    if not interaction_id:
        raise ValueError("Gemini started a background interaction without an ID.")
    try:
        deadline = time.monotonic() + timeout_seconds
        while _interaction_status(response) == "IN_PROGRESS":
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Gemini video analysis did not finish within "
                    f"{timeout_seconds:g} seconds."
                )
            if progress_callback:
                progress_callback("Gemini is reviewing the video timeline...")
            time.sleep(poll_interval_seconds)
            response = client.interactions.get(id=interaction_id)
        status = _interaction_status(response)
        if status not in {"COMPLETED", "SUCCEEDED"}:
            errors = getattr(response, "errors", None)
            details = f": {errors}" if errors else ""
            raise ValueError(
                f"Gemini video analysis ended with status "
                f"{status or 'unknown'}{details}."
            )
        return response
    finally:
        client.interactions.delete(id=interaction_id)


def _interaction_status(response: Any) -> str:
    status = getattr(response, "status", None)
    return str(getattr(status, "name", status) or "").upper()


def parse_video_analysis(output_text: str, duration_seconds: float) -> dict[str, Any]:
    """Validate and normalize Gemini's structured temporal analysis."""
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("Video duration must be a positive finite number.")
    result = json.loads(_strip_json_fence(output_text))
    if not isinstance(result, dict):
        raise ValueError("Gemini video analysis must be a JSON object.")
    events = result.get("events")
    observations = result.get("frame_observations")
    if not isinstance(events, list) or not isinstance(observations, list):
        raise ValueError("Gemini video analysis is missing events or frame observations.")

    normalized_events: list[dict[str, Any]] = []
    event_ids: set[str] = set()
    for index, event in enumerate(events, start=1):
        if not isinstance(event, dict):
            raise ValueError(f"Gemini returned invalid data for event {index}.")
        start = _valid_offset(event.get("first_observed_seconds"), duration_seconds)
        end = _valid_offset(event.get("last_observed_seconds"), duration_seconds)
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
        event_type = event_type.strip().lower()
        raw_event_id = event.get("event_id", "")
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
        supporting_offsets = _number_list(
            event.get("supporting_timestamps_seconds"),
            f"supporting timestamps for event {index}",
        )
        if not supporting_offsets:
            raise ValueError(f"Gemini returned no supporting timestamps for event {index}.")
        location_zone = event.get("location_zone")
        if "location_zone" not in event or (
            location_zone is not None and not isinstance(location_zone, str)
        ):
            raise ValueError(f"Gemini returned an invalid location for event {index}.")
        duration_estimate = _required_number(
            event.get("estimated_duration_seconds"),
            f"estimated duration for event {index}",
        )
        if duration_estimate < 0 or duration_estimate > duration_seconds:
            raise ValueError(
                f"Gemini returned an impossible duration for event {index}."
            )
        normalized_events.append(
            {
                "event_id": event_id,
                "event_type": event_type,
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
                    _format_video_offset(_valid_offset(value, duration_seconds))
                    for value in supporting_offsets
                ],
                "first_observed_offset_seconds": start,
                "last_observed_offset_seconds": end,
            }
        )

    normalized_observations: list[dict[str, Any]] = []
    for index, observation in enumerate(observations, start=1):
        if not isinstance(observation, dict):
            raise ValueError(f"Gemini returned invalid frame observation {index}.")
        timestamp = _valid_offset(
            observation.get("timestamp_seconds"), duration_seconds
        )
        description = observation.get("description")
        activity = observation.get("activity")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(
                f"Gemini omitted the description for frame observation {index}."
            )
        if not isinstance(activity, str) or not activity.strip():
            raise ValueError(
                f"Gemini omitted the activity for frame observation {index}."
            )
        event_refs = _string_list(
            observation.get("event_ids"), f"event IDs for frame observation {index}"
        )
        unknown_event_refs = set(event_refs) - event_ids
        if unknown_event_refs:
            raise ValueError(
                f"Gemini associated frame observation {index} with unknown event IDs: "
                f"{', '.join(sorted(unknown_event_refs))}."
            )
        normalized_observations.append(
            {
                "offset_seconds": timestamp,
                "description": description,
                "objects": _string_list(
                    observation.get("objects"), f"objects for frame observation {index}"
                ),
                "activity": activity.strip(),
                "confidence": _confidence(observation.get("confidence")),
                "event_ids": event_refs,
            }
        )
    return {"events": normalized_events, "frame_observations": normalized_observations}


def _align_frame_observations(
    observations: list[dict[str, Any]], sampled_frames: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if len(observations) != len(sampled_frames):
        raise ValueError(
            "Gemini returned an unexpected number of timestamped frame observations."
        )
    aligned: list[dict[str, Any]] = []
    for index, (observation, frame) in enumerate(
        zip(observations, sampled_frames), start=1
    ):
        expected = float(frame["offset_seconds"])
        if abs(observation["offset_seconds"] - expected) > 1.0:
            raise ValueError(
                f"Gemini's frame observation {index} does not match its requested timestamp."
            )
        aligned.append({**observation, "offset_seconds": expected})
    return aligned


def create_indexed_frames(
    sampled_frames: list[dict[str, Any]],
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pair native-video observations with local representative-frame thumbnails."""
    if len(sampled_frames) != len(observations):
        raise ValueError("Every indexed thumbnail must have one video observation.")
    return [
        {
            "frame_id": f"FRAME-{index:03}",
            "timestamp": "",
            "video_timestamp": _format_video_offset(sample["offset_seconds"]),
            "offset_seconds": float(sample["offset_seconds"]),
            "location": "Video frame",
            "visual_location": "Not identified",
            "altitude_m": None,
            "description": observation["description"],
            "objects": observation["objects"],
            "activity": observation["activity"],
            "confidence": observation["confidence"],
            "source": "Gemini native video analysis",
            "event_ids": observation["event_ids"],
            "thumbnail": sample["image_bytes"],
        }
        for index, (sample, observation) in enumerate(
            zip(sampled_frames, observations), start=1
        )
    ]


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
    patrol_start = None
    if frames:
        first_frame = min(
            frames, key=lambda frame: float(frame.get("offset_seconds", 0.0))
        )
        patrol_start = datetime.fromisoformat(first_frame["timestamp"]) - timedelta(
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
                "patrol_timestamp": frame.get("timestamp"),
                "simulated_sector": frame.get("location"),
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
                        patrol_start + timedelta(seconds=start)
                    ).isoformat(timespec="milliseconds")
                    if patrol_start
                    else None
                ),
                "simulated_end_timestamp": (
                    (
                        patrol_start + timedelta(seconds=end)
                    ).isoformat(timespec="milliseconds")
                    if patrol_start
                    else None
                ),
                "associated_frame_ids": associated_frame_ids,
                "telemetry_note": (
                    "Patrol times and any correlated coordinates are illustrative "
                    "simulations aligned by clip offset, not visual observations or "
                    "measured drone data."
                ),
            }
        )
    return correlated


def _valid_offset(value: Any, duration_seconds: float) -> float:
    number = _required_number(value, "video timestamp")
    if not math.isfinite(number) or number < 0 or number > duration_seconds + 1.0:
        raise ValueError("Gemini returned a timestamp outside the video duration.")
    return min(number, duration_seconds)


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
    milliseconds = round(max(0.0, offset_seconds) * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{milliseconds:03}"


def _video_offset_seconds(timestamp: str) -> float:
    hours, minutes, seconds = timestamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def analyze_sampled_frames(
    sampled_frames: list[dict[str, Any]], api_key: str
) -> list[dict[str, Any]]:
    """Analyze sampled images with Gemini and normalize observations."""
    client = genai.Client(api_key=api_key)
    prompt = (
        "Analyze the following sampled frames from a property-security drone. "
        "For every image, return one observation in the same order with keys "
        "description (concise, visible facts only), objects (array of short labels), "
        "activity (short label), and confidence (number 0 to 1). Do not infer identity, "
        "intent, or details not visible. If uncertain, say so in the description and "
        "use a low confidence."
    )
    interaction_input: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for index, frame in enumerate(sampled_frames, start=1):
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
        model=MODEL_NAME,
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
    for index, (observation, sampled) in enumerate(zip(result, sampled_frames), start=1):
        if not isinstance(observation, dict):
            raise ValueError(f"Gemini returned invalid data for frame {index}.")
        objects = observation.get("objects", [])
        if not isinstance(objects, list):
            objects = []
        confidence = observation.get("confidence", 0.0)
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = 0.0
        normalized.append(
            {
                "frame_id": f"UPLOAD-{index:03}",
                "timestamp": "",
                "location": "Video frame",
                "altitude_m": None,
                "description": str(observation.get("description", "Unclear frame.")),
                "objects": [str(item) for item in objects],
                "activity": str(observation.get("activity", "observed")),
                "confidence": confidence,
                "source": "Gemini video analysis",
                "thumbnail": sampled["image_bytes"],
                "offset_seconds": sampled["offset_seconds"],
            }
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
        f"{frame.get('video_timestamp', frame['timestamp'][11:19])} | "
        f"{frame.get('description', '')}"
        for frame in frames
    )
    event_context = "\n".join(
        f"{event.get('first_observed_timestamp')}–"
        f"{event.get('last_observed_timestamp')} | "
        f"{event.get('object_category')} | {event.get('description')}"
        for event in events or []
    )
    response = client.interactions.create(
        model=model_name or MODEL_NAME,
        input=(
            "Write exactly one concise sentence summarizing this native-video "
            "analysis and its timestamped indexed observations. State only what "
            "the evidence supports; do not identify people or infer intent.\n\n"
            f"Temporal events:\n{event_context or 'None identified'}\n\n"
            f"Indexed observations:\n{context}"
        ),
        store=False,
    )
    if not response.output_text:
        raise ValueError("Gemini returned no summary.")
    return response.output_text.strip()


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
        f"Video offset {frame.get('video_timestamp', 'unknown')} | "
        f"Objects: {', '.join(frame.get('objects', [])) or 'none'} | "
        f"Visual zone: {frame.get('visual_location', 'unknown')} | "
        f"Simulated telemetry: {frame.get('altitude_m', 'unknown')} m, "
        f"local position {frame.get('position_x_m', 'unknown')} m east / "
        f"{frame.get('position_y_m', 'unknown')} m north | "
        f"{frame.get('description', '')}"
        for frame in frames
    )
    event_context = "\n".join(
        f"{event.get('first_observed_timestamp')}–"
        f"{event.get('last_observed_timestamp')} | "
        f"{event.get('object_category')} | {event.get('description')} | "
        f"Confidence: {event.get('confidence')} | "
        "Simulated telemetry only: "
        f"{event.get('simulated_telemetry', [])}"
        for event in events or []
    )
    response = client.interactions.create(
        model=model_name or MODEL_NAME,
        input=(
            "You are a cautious drone security analyst. Answer the user's question "
            "using only the observations and temporal events below. Distinguish "
            "visual evidence from "
            "unknowns; telemetry values and local position are simulated, not measured "
            "from the video. "
            "Do not identify people or infer intent. Keep the answer brief.\n\n"
            f"Temporal events:\n{event_context or 'None'}\n\n"
            f"Indexed observations:\n{context}\n\nQuestion: {question}"
        ),
        store=False,
    )
    if not response.output_text:
        raise ValueError("Gemini returned no answer.")
    return response.output_text.strip()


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
