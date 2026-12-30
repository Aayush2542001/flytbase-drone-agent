from datetime import datetime

from src.drone_security.simulator import simulate_telemetry


def test_simulated_telemetry_tracks_frame_offsets_and_marks_synthetic_fields():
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
    assert enriched[0]["position_x_m"] != enriched[1]["position_x_m"]
    assert enriched[0]["position_y_m"] != enriched[1]["position_y_m"]
    assert 0 < enriched[0]["altitude_m"] < 25
    assert enriched[0]["objects"] == ["truck"]
