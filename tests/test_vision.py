import json
from base64 import b64encode
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.drone_security import vision


def test_gemini_frame_results_are_normalized_without_live_api_call(monkeypatch):
    class FakeInteractions:
        def create(self, **kwargs):
            assert kwargs["model"] == vision.MODEL_NAME
            assert kwargs["store"] is False
            assert kwargs["input"][1] == {
                "type": "text",
                "text": "Frame 1, video offset 4.5 seconds:",
            }
            assert kwargs["input"][2] == {
                "type": "image",
                "data": b64encode(b"sample-frame").decode("ascii"),
                "mime_type": "image/jpeg",
            }
            assert kwargs["response_format"]["mime_type"] == "application/json"
            return SimpleNamespace(
                output_text=json.dumps(
                    {
                        "observations": [
                            {
                                "description": "A person walks beside a vehicle.",
                                "objects": ["person", "vehicle"],
                                "activity": "walking",
                                "confidence": 0.87,
                            }
                        ]
                    }
                )
            )

    monkeypatch.setattr(
        vision.genai,
        "Client",
        lambda api_key: SimpleNamespace(interactions=FakeInteractions()),
    )
    sampled = [{"offset_seconds": 4.5, "image_bytes": b"sample-frame"}]

    observations = vision.analyze_sampled_frames(sampled, "test-key")

    assert len(observations) == 1
    assert observations[0]["frame_id"] == "UPLOAD-001"
    assert observations[0]["offset_seconds"] == 4.5
    assert observations[0]["objects"] == ["person", "vehicle"]
    assert observations[0]["confidence"] == 0.87
    assert observations[0]["thumbnail"] == b"sample-frame"


def test_gemini_frame_results_reject_invalid_json(monkeypatch):
    class FakeInteractions:
        def create(self, **kwargs):
            return SimpleNamespace(output_text="not-json")

    monkeypatch.setattr(
        vision.genai,
        "Client",
        lambda api_key: SimpleNamespace(interactions=FakeInteractions()),
    )

    with pytest.raises(json.JSONDecodeError):
        vision.analyze_sampled_frames(
            [{"offset_seconds": 0, "image_bytes": b"sample-frame"}],
            "test-key",
        )


def test_summary_and_follow_up_use_interactions_without_storing(monkeypatch):
    calls = []

    class FakeInteractions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(output_text="A person is visible in sampled frames.")

    monkeypatch.setattr(
        vision.genai,
        "Client",
        lambda api_key: SimpleNamespace(interactions=FakeInteractions()),
    )
    frames = [
        {
            "timestamp": "2025-01-01 00:01:00",
            "location": "main gate",
            "objects": ["person"],
            "altitude_m": 12,
            "position_x_m": 1,
            "position_y_m": 2,
            "description": "A person is visible near a gate.",
        }
    ]

    assert vision.summarize_observations(frames, "test-key") == (
        "A person is visible in sampled frames."
    )
    assert vision.answer_with_context("What is visible?", frames, "test-key") == (
        "A person is visible in sampled frames."
    )
    assert len(calls) == 2
    assert all(call["model"] == vision.MODEL_NAME for call in calls)
    assert all(call["store"] is False for call in calls)


def video_analysis_payload():
    return {
        "events": [
            {
                "event_id": "EV-1",
                "event_type": "vehicle_stop",
                "object_category": "car",
                "description": "A car remains stationary near the north gate.",
                "first_observed_seconds": 2,
                "last_observed_seconds": 7,
                "estimated_duration_seconds": 5,
                "location_zone": "north gate",
                "observations": ["The car is stopped beside the gate."],
                "confidence": 0.9,
                "supporting_timestamps_seconds": [2, 5, 7],
            }
        ],
        "frame_observations": [
            {
                "timestamp_seconds": 0,
                "description": "A driveway is visible.",
                "objects": [],
                "activity": "empty",
                "confidence": 0.8,
                "event_ids": [],
            },
            {
                "timestamp_seconds": 5,
                "description": "A car is stopped near the gate.",
                "objects": ["car"],
                "activity": "stationary",
                "confidence": 0.9,
                "event_ids": ["EV-1"],
            },
        ],
    }


def test_native_video_upload_waits_analyzes_temporally_and_deletes_remote_file(
    monkeypatch,
):
    payload = json.dumps(video_analysis_payload())
    upload_paths = []
    deleted_files = []
    interaction_requests = []
    file_polls = []
    interaction_polls = []
    deleted_interactions = []
    uploaded_file = SimpleNamespace(
        name="files/video-1",
        uri="https://generativelanguage.googleapis.com/files/video-1",
        mime_type="video/mp4",
        state=SimpleNamespace(name="PROCESSING"),
    )
    active_file = SimpleNamespace(**{**vars(uploaded_file), "state": "ACTIVE"})

    class FakeFiles:
        def upload(self, *, file, config):
            upload_paths.append(Path(file))
            assert Path(file).is_file()
            assert config["mime_type"] == "video/mp4"
            return uploaded_file

        def get(self, *, name):
            file_polls.append(name)
            return active_file

        def delete(self, *, name):
            deleted_files.append(name)

    class FakeInteractions:
        def create(self, **kwargs):
            interaction_requests.append(kwargs)
            return SimpleNamespace(id="interaction-1", status="IN_PROGRESS")

        def get(self, *, id):
            interaction_polls.append(id)
            return SimpleNamespace(
                id=id, status="COMPLETED", output_text=payload
            )

        def delete(self, *, id):
            deleted_interactions.append(id)

    monkeypatch.setattr(
        vision.genai,
        "Client",
        lambda api_key: SimpleNamespace(
            files=FakeFiles(), interactions=FakeInteractions()
        ),
    )
    monkeypatch.setattr(vision.time, "sleep", lambda seconds: None)
    samples = [
        {"offset_seconds": 0.0, "duration_seconds": 10.0, "image_bytes": b"thumb0"},
        {"offset_seconds": 5.0, "duration_seconds": 10.0, "image_bytes": b"thumb5"},
    ]

    analysis = vision.analyze_video(
        b"actual mp4 bytes",
        "patrol.mp4",
        samples,
        "test-key",
        poll_interval_seconds=0,
        model_name="gemini-test-video-model",
    )

    assert file_polls == ["files/video-1"]
    assert interaction_polls == ["interaction-1"]
    assert deleted_interactions == ["interaction-1"]
    assert deleted_files == ["files/video-1"]
    assert not upload_paths[0].exists()
    request = interaction_requests[0]
    assert request["model"] == "gemini-test-video-model"
    assert request["input"][0] == {
        "type": "video",
        "uri": uploaded_file.uri,
        "mime_type": "video/mp4",
        "processing": "auto",
    }
    assert request["background"] is True
    assert request["store"] is True
    assert len(analysis["events"]) == 1
    assert analysis["events"][0]["first_observed_timestamp"] == "00:00:02.000"
    assert analysis["frame_observations"][1]["offset_seconds"] == 5.0


def test_native_video_processing_failure_is_reported_and_never_uses_frame_api(
    monkeypatch,
):
    deleted = []

    class FakeFiles:
        def upload(self, **kwargs):
            return SimpleNamespace(
                name="files/bad",
                uri="video-uri",
                mime_type="video/mp4",
                state="FAILED",
            )

        def delete(self, *, name):
            deleted.append(name)

    class FakeInteractions:
        def create(self, **kwargs):
            raise AssertionError("Failed Files API processing must stop inference.")

    monkeypatch.setattr(
        vision.genai,
        "Client",
        lambda api_key: SimpleNamespace(
            files=FakeFiles(), interactions=FakeInteractions()
        ),
    )
    samples = [{"offset_seconds": 0.0, "duration_seconds": 1.0, "image_bytes": b"x"}]

    with pytest.raises(ValueError, match="processing failed"):
        vision.analyze_video(
            b"mp4",
            "patrol.mp4",
            samples,
            "test-key",
            poll_interval_seconds=0,
        )
    assert deleted == ["files/bad"]


def test_native_video_quota_failure_is_reported_and_remote_resources_are_deleted(
    monkeypatch,
):
    deleted_files = []
    deleted_interactions = []

    class FakeFiles:
        def upload(self, **kwargs):
            return SimpleNamespace(
                name="files/over-quota",
                uri="video-uri",
                mime_type="video/mp4",
                state="ACTIVE",
            )

        def delete(self, *, name):
            deleted_files.append(name)

    class FakeInteractions:
        def create(self, **kwargs):
            return SimpleNamespace(
                id="interaction-over-quota",
                status="FAILED",
                errors=[{"code": "RESOURCE_EXHAUSTED"}],
            )

        def delete(self, *, id):
            deleted_interactions.append(id)

    monkeypatch.setattr(
        vision.genai,
        "Client",
        lambda api_key: SimpleNamespace(
            files=FakeFiles(), interactions=FakeInteractions()
        ),
    )
    samples = [{"offset_seconds": 0.0, "duration_seconds": 1.0, "image_bytes": b"x"}]

    with pytest.raises(ValueError, match="RESOURCE_EXHAUSTED"):
        vision.analyze_video(
            b"mp4",
            "patrol.mp4",
            samples,
            "test-key",
            poll_interval_seconds=0,
        )

    assert deleted_interactions == ["interaction-over-quota"]
    assert deleted_files == ["files/over-quota"]


def test_temporal_response_rejects_timestamp_outside_video_duration():
    payload = video_analysis_payload()
    payload["events"][0]["last_observed_seconds"] = 12

    with pytest.raises(ValueError, match="outside the video duration"):
        vision.parse_video_analysis(json.dumps(payload), duration_seconds=10)


def test_temporal_response_rejects_unknown_frame_event_associations():
    payload = video_analysis_payload()
    payload["frame_observations"][0]["event_ids"] = ["not-an-event"]

    with pytest.raises(ValueError, match="unknown event IDs"):
        vision.parse_video_analysis(json.dumps(payload), duration_seconds=10)


def test_event_frame_association_and_telemetry_are_labeled_simulated():
    payload = vision.parse_video_analysis(
        json.dumps(video_analysis_payload()), duration_seconds=10
    )
    samples = [
        {"offset_seconds": 0.0, "image_bytes": b"thumb0"},
        {"offset_seconds": 5.0, "image_bytes": b"thumb5"},
    ]
    frames = vision.create_indexed_frames(
        samples, payload["frame_observations"]
    )
    from datetime import datetime

    from src.drone_security.simulator import simulate_telemetry

    frames = simulate_telemetry(frames, datetime.fromisoformat("2026-12-30T00:00:00"))
    frames = vision.associate_events_to_frames(payload["events"], frames)
    events = vision.correlate_events_with_telemetry(payload["events"], frames)

    assert frames[1]["event_ids"] == ["EV-1"]
    assert events[0]["associated_frame_ids"] == ["FRAME-001", "FRAME-002"]
    assert events[0]["simulated_telemetry"][0]["source"] == "Simulated"
    assert events[0]["simulated_start_timestamp"] == "2026-12-30T00:00:02.000"
    assert "not visual observations" in events[0]["telemetry_note"]


def test_telemetry_correlation_omits_distant_frames_but_keeps_simulated_event_time():
    from datetime import datetime

    from src.drone_security.simulator import simulate_telemetry

    frames = vision.create_indexed_frames(
        [
            {"offset_seconds": 0.0, "image_bytes": b"thumb"},
            {"offset_seconds": 5.0, "image_bytes": b"thumb"},
        ],
        [
            {
                "description": "Empty scene.",
                "objects": [],
                "activity": "empty",
                "confidence": 0.8,
                "event_ids": [],
            },
            {
                "description": "Empty scene.",
                "objects": [],
                "activity": "empty",
                "confidence": 0.8,
                "event_ids": [],
            },
        ],
    )
    frames = simulate_telemetry(
        frames, datetime.fromisoformat("2026-12-30T12:00:00")
    )
    event = {
        "event_id": "EV-remote",
        "first_observed_offset_seconds": 30.0,
        "last_observed_offset_seconds": 35.0,
        "supporting_timestamps": ["00:00:30.000"],
    }

    correlated = vision.correlate_events_with_telemetry([event], frames)[0]

    assert correlated["simulated_telemetry"] == []
    assert correlated["simulated_start_timestamp"] == "2026-12-30T12:00:30.000"
