from datetime import datetime

from src.drone_security.simulator import simulate_telemetry


def test_docked_camera_telemetry_is_fixed_and_aligned_to_video_offsets():
    frames = [
        {"frame_id": "F-001", "offset_seconds": 0.0, "objects": ["truck"]},
        {"frame_id": "F-002", "offset_seconds": 2.5, "objects": ["truck"]},
        {"frame_id": "F-003", "offset_seconds": 3.5, "objects": ["truck"]},
    ]

    enriched = simulate_telemetry(
        frames,
        datetime.fromisoformat("2026-12-30T23:59:58"),
    )

    assert enriched[0]["timestamp"] == "2026-12-30T23:59:58.000"
    assert enriched[1]["timestamp"] == "2026-12-31T00:00:00.500"
    assert enriched[0]["telemetry_source"] == "Simulated"
    assert enriched[1]["telemetry_source"] == "Simulated"
    assert {frame["location"] for frame in enriched} == {"Docked camera"}
    assert {frame["position_x_m"] for frame in enriched} == {0.0}
    assert {frame["position_y_m"] for frame in enriched} == {0.0}
    assert {frame["altitude_m"] for frame in enriched} == {12.0}
    assert enriched[0]["objects"] == ["truck"]
