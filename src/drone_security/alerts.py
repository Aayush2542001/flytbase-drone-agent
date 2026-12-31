"""Transparent alert rules for analyzed frames and simulated telemetry."""

from __future__ import annotations

import re
from datetime import datetime, time
from typing import Any


def evaluate_alerts(
    frames: list[dict[str, Any]],
    *,
    events: list[dict[str, Any]] | None = None,
    vehicle_stop_threshold_seconds: float = 120.0,
    low_altitude_threshold_m: float = 8.0,
) -> list[dict[str, Any]]:
    """Evaluate temporal video events and the existing simulated-telemetry rules."""
    if vehicle_stop_threshold_seconds < 0:
        raise ValueError("Vehicle stop threshold must be zero or greater.")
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

    for event in events or []:
        category = str(event.get("object_category", "")).lower()
        description = str(event.get("description", "")).lower()
        location_zone = str(event.get("location_zone") or "").lower()
        event_type = str(event.get("event_type", "")).lower()
        vehicle_labels = {
            "automobile",
            "bus",
            "car",
            "lorry",
            "motorcycle",
            "pickup",
            "sedan",
            "suv",
            "truck",
            "van",
            "vehicle",
        }
        is_vehicle = bool(
            vehicle_labels.intersection(re.findall(r"[a-z]+", category))
        )
        is_stationary = event_type in {"vehicle_stop", "stationary_presence"} or any(
            word in description for word in ("stationary", "stopped", "parked")
        )
        near_gate = "gate" in description or "gate" in location_zone
        duration = float(event.get("estimated_duration_seconds", 0.0))
        if (
            is_vehicle
            and is_stationary
            and near_gate
            and duration >= vehicle_stop_threshold_seconds
        ):
            event_id = str(event.get("event_id", "UNKNOWN-EVENT"))
            alerts.append(
                {
                    "alert_id": f"VEHICLE-STOP-{event_id}",
                    "event_id": event_id,
                    "severity": "Medium",
                    "category": "Extended vehicle stop",
                    "message": (
                        f"Video analysis reports a vehicle stationary near "
                        f"{event.get('location_zone') or 'an unidentified gate area'} "
                        f"for an estimated {duration:g} seconds."
                    ),
                    "timestamp": event.get("first_observed_timestamp", ""),
                    "frame_id": next(
                        iter(event.get("associated_frame_ids", [])), event_id
                    ),
                    "rule": (
                        f"Vehicle category + stationary event near a gate + estimated "
                        f"duration >= {vehicle_stop_threshold_seconds:g} seconds. "
                        "This is a visual-model estimate, not continuous identity tracking."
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
