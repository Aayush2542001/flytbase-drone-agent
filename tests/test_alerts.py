from src.drone_security.alerts import evaluate_alerts


def test_repeated_person_detections_raise_overnight_activity_alert():
    frames = [
        {
            "frame_id": f"NIGHT-{index}",
            "timestamp": f"2026-12-30T00:0{index}:00",
            "location": "North perimeter",
            "objects": ["person"],
            "altitude_m": 16,
            "telemetry_source": "Simulated",
        }
        for index in range(1, 4)
    ]

    alerts = evaluate_alerts(frames)

    assert len(alerts) == 1
    assert alerts[0]["category"] == "Overnight activity"
    assert alerts[0]["severity"] == "High"
    assert "3 sampled frame(s)" in alerts[0]["rule"]
    assert "identity" in alerts[0]["rule"]


def test_daytime_person_does_not_raise_overnight_alert():
    frame = {
        "frame_id": "DAY-001",
        "timestamp": "2026-12-30T12:00:00",
        "location": "North perimeter",
        "objects": ["person"],
        "altitude_m": 16,
        "telemetry_source": "Simulated",
    }

    assert evaluate_alerts([frame]) == []


def test_pedestrian_label_counts_as_person_for_overnight_rule():
    frame = {
        "frame_id": "NIGHT-PED-001",
        "timestamp": "2026-12-30T00:01:00",
        "location": "Sector A",
        "objects": ["pedestrian"],
        "altitude_m": 16,
        "telemetry_source": "Simulated",
    }

    alerts = evaluate_alerts([frame])

    assert len(alerts) == 1
    assert alerts[0]["category"] == "Overnight activity"


def test_low_simulated_altitude_raises_safety_notice():
    frame = {
        "frame_id": "SAFE-001",
        "timestamp": "2026-12-30T12:00:00",
        "location": "North perimeter",
        "objects": ["person"],
        "altitude_m": 5,
        "telemetry_source": "Simulated",
    }

    alerts = evaluate_alerts([frame])

    assert len(alerts) == 1
    assert alerts[0]["category"] == "Simulated flight safety"
    assert "real clearance is not measured" in alerts[0]["rule"]


def test_real_telemetry_does_not_use_simulated_altitude_rule():
    frame = {
        "frame_id": "REAL-001",
        "timestamp": "2026-12-30T12:00:00",
        "location": "North perimeter",
        "objects": ["person"],
        "altitude_m": 5,
        "telemetry_source": "Device",
    }

    assert evaluate_alerts([frame]) == []
