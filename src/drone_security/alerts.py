"""Transparent alert rules for analyzed frames and simulated telemetry."""

from __future__ import annotations

from datetime import datetime, time
from typing import Any


def evaluate_alerts(
    frames: list[dict[str, Any]],
    *,
    low_altitude_threshold_m: float = 8.0,
) -> list[dict[str, Any]]:
    """Flag overnight person detections and simulated low-altitude observations."""
    alerts: list[dict[str, Any]] = []
    night_groups: dict[str, list[dict[str, Any]]] = {}
    for frame in frames:
        has_person = _has_person(frame.get("objects", []))
        if has_person and _is_overnight(frame.get("timestamp", "")):
            night_groups.setdefault(
                str(frame.get("location", "Unknown sector")), []
            ).append(frame)

    for location, group in night_groups.items():
        group.sort(key=lambda item: item["timestamp"])
        repeated = len(group) > 1
        alerts.append(
            {
                "alert_id": f"NIGHT-PERSON-{group[0]['frame_id']}",
                "severity": "High" if len(group) >= 3 else "Medium",
                "category": "Overnight activity",
                "message": (
                    f"{'Repeated possible person detections' if repeated else 'Person detected'} "
                    f"during overnight patrol at {location}, "
                    f"{_clock(group[0]['timestamp'])}."
                ),
                "timestamp": group[0]["timestamp"],
                "frame_id": group[0]["frame_id"],
                "rule": (
                    f"Person label appears in {len(group)} sampled frame(s) during "
                    "the overnight window. This does not verify identity or continuous presence."
                ),
            }
        )

    for frame in frames:
        altitude = frame.get("altitude_m")
        has_person = _has_person(frame.get("objects", []))
        if (
            has_person
            and altitude is not None
            and float(altitude) < low_altitude_threshold_m
            and frame.get("telemetry_source") == "Simulated"
        ):
            alerts.append(
                {
                    "alert_id": f"LOW-ALTITUDE-{frame['frame_id']}",
                    "severity": "Medium",
                    "category": "Simulated flight safety",
                    "message": (
                        f"Person visible while simulated drone altitude is "
                        f"{float(altitude):g} m at {frame.get('location', 'unknown sector')}."
                    ),
                    "timestamp": frame["timestamp"],
                    "frame_id": frame["frame_id"],
                    "rule": (
                        f"Person label and simulated altitude below "
                        f"{low_altitude_threshold_m:g} m; real clearance is not measured."
                    ),
                }
            )
    return alerts


def _is_overnight(timestamp: str) -> bool:
    try:
        clock = datetime.fromisoformat(timestamp).time()
    except (TypeError, ValueError):
        return False
    return clock >= time(22, 0) or clock < time(5, 0)


def _clock(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).strftime("%H:%M")


def _has_person(objects: list[Any]) -> bool:
    person_labels = {"person", "people", "human", "pedestrian"}
    return any(
        str(item).strip().lower() in person_labels
        or "person" in str(item).strip().lower()
        or "human" in str(item).strip().lower()
        for item in objects
    )
