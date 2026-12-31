"""Helpers for displaying Gemini-classified visual alerts."""

from __future__ import annotations

from typing import Any


def is_gemini_alert(event: dict[str, Any]) -> bool:
    """Return whether Gemini classified an event as a visual alert."""
    classification = event.get("classification")
    return (
        isinstance(classification, str)
        and classification.strip().lower() == "alert"
    )
