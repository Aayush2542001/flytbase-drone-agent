"""Gemini-powered sampled-frame analysis and grounded analyst responses."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from io import BytesIO
from typing import Any

import cv2
from google import genai
from google.genai import types
from PIL import Image


MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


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
                        "image_bytes": buffer.getvalue(),
                    }
                )
            capture.release()
    except cv2.error as exc:
        raise ValueError(f"Unable to decode the uploaded video: {exc}") from exc

    if not sampled:
        raise ValueError("No readable frames were found in this video.")
    return sampled


def analyze_sampled_frames(
    sampled_frames: list[dict[str, Any]], api_key: str
) -> list[dict[str, Any]]:
    """Analyze sampled images with Gemini and normalize observations."""
    client = genai.Client(api_key=api_key)
    prompt_parts: list[Any] = [
        (
            "Analyze the following sampled frames from a property-security drone. "
            "For every image, return one JSON array item in the same order with "
            "keys description (concise, visible facts only), objects (array of "
            "short labels), activity (short label), and confidence (number 0 to 1). "
            "Do not infer identity, intent, or details not visible. If uncertain, "
            "say so in the description and use a low confidence."
        )
    ]
    for index, frame in enumerate(sampled_frames, start=1):
        prompt_parts.extend(
            [
                f"Frame {index}, video offset {frame['offset_seconds']:.1f} seconds:",
                types.Part.from_bytes(data=frame["image_bytes"], mime_type="image/jpeg"),
            ]
        )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt_parts,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    if not response.text:
        raise ValueError("Gemini returned no frame analysis.")
    result = json.loads(_strip_json_fence(response.text))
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


def summarize_observations(frames: list[dict[str, Any]], api_key: str) -> str:
    """Summarize an analyzed clip in one cautious, evidence-grounded sentence."""
    client = genai.Client(api_key=api_key)
    context = "\n".join(
        f"{frame['timestamp'][11:19]} | {frame.get('location', 'unknown')} | "
        f"{frame.get('description', '')}"
        for frame in frames
    )
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=(
            "Write exactly one concise sentence summarizing these sampled drone "
            "observations. State only what the observations support and mention "
            "that the video was sampled if helpful.\n\n"
            f"{context}"
        ),
    )
    if not response.text:
        raise ValueError("Gemini returned no summary.")
    return response.text.strip()


def answer_with_context(
    question: str, frames: list[dict[str, Any]], api_key: str
) -> str:
    """Answer a follow-up using only the indexed observations as context."""
    client = genai.Client(api_key=api_key)
    context = "\n".join(
        f"{frame['timestamp']} | {frame.get('location', 'unknown')} | "
        f"Objects: {', '.join(frame.get('objects', [])) or 'none'} | "
        f"Telemetry: simulated, {frame.get('altitude_m', 'unknown')} m, "
        f"local position {frame.get('position_x_m', 'unknown')} m east / "
        f"{frame.get('position_y_m', 'unknown')} m north | "
        f"{frame.get('description', '')}"
        for frame in frames
    )
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=(
            "You are a cautious drone security analyst. Answer the user's question "
            "using only the observations below. Distinguish observed facts from "
            "unknowns; telemetry values and local position are simulated, not measured "
            "from the video. "
            "Do not identify people or infer intent. Keep the answer brief.\n\n"
            f"Observations:\n{context}\n\nQuestion: {question}"
        ),
    )
    if not response.text:
        raise ValueError("Gemini returned no answer.")
    return response.text.strip()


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
