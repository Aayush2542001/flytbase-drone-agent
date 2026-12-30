"""Generate clearly labeled synthetic telemetry for a sampled video."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any


WAYPOINTS = ("Sector A", "Sector B", "Sector C", "Sector D")


def simulate_telemetry(
    frames: list[dict[str, Any]],
    start_time: datetime,
) -> list[dict[str, Any]]:
    """Attach reproducible timestamp, route position, and altitude to video frames.

    Local XY positions, altitude, and time are illustrative simulation values;
    the source clips do not include synchronized drone telemetry.
    """
    if not frames:
        return []

    offsets = [max(0.0, float(frame.get("offset_seconds", 0.0))) for frame in frames]
    duration = max(offsets[-1], 1.0)
    simulated: list[dict[str, Any]] = []
    for frame, offset in zip(frames, offsets):
        progress = offset / duration
        angle = 2 * math.pi * progress
        waypoint_index = int((progress * len(WAYPOINTS)) % len(WAYPOINTS))
        altitude = 12.0 + 6.0 * math.sin(angle + math.pi / 4)
        timestamp = (start_time + timedelta(seconds=offset)).isoformat(
            timespec="milliseconds"
        )
        simulated.append(
            {
                **frame,
                "timestamp": timestamp,
                "location": WAYPOINTS[waypoint_index],
                "altitude_m": round(altitude, 1),
                "position_x_m": round(18.0 * math.cos(angle), 1),
                "position_y_m": round(18.0 * math.sin(angle), 1),
                "telemetry_source": "Simulated",
            }
        )
    return simulated
