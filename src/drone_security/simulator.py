"""Generate clearly labeled synthetic telemetry for a sampled video."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any


CAMERA_ALTITUDE_M = 12.0
CAMERA_POSITION_X_M = 0.0
CAMERA_POSITION_Y_M = 0.0


def simulate_telemetry(
    frames: list[dict[str, Any]],
    start_time: datetime,
) -> list[dict[str, Any]]:
    """Attach offset-aligned timestamps and fixed, simulated camera telemetry.

    Position and altitude are illustrative placeholders, not measured camera
    metadata or synchronized telemetry from the source clips.
    """
    if not frames:
        return []

    simulated: list[dict[str, Any]] = []
    for frame in frames:
        offset = max(0.0, float(frame.get("offset_seconds", 0.0)))
        timestamp = (start_time + timedelta(seconds=offset)).isoformat(
            timespec="milliseconds"
        )
        simulated.append(
            {
                **frame,
                "timestamp": timestamp,
                "location": "Docked camera",
                "altitude_m": CAMERA_ALTITUDE_M,
                "position_x_m": CAMERA_POSITION_X_M,
                "position_y_m": CAMERA_POSITION_Y_M,
                "telemetry_source": "Simulated",
            }
        )
    return simulated
