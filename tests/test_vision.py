from base64 import b64encode
import json
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from src.drone_security import vision


def test_avi_browser_preview_is_seekable_mp4(tmp_path):
    source_path = tmp_path / "source.avi"
    writer = vision.cv2.VideoWriter(
        str(source_path),
        vision.cv2.VideoWriter_fourcc(*"XVID"),
        10,
        (64, 48),
    )
    assert writer.isOpened()
    for frame_number in range(20):
        frame = np.full((48, 64, 3), frame_number, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    preview_bytes = vision.create_browser_preview(
        source_path.read_bytes(),
        source_path.name,
    )
    preview_path = tmp_path / "preview.mp4"
    preview_path.write_bytes(preview_bytes)
    capture = vision.cv2.VideoCapture(str(preview_path))
    assert capture.isOpened()
    assert capture.get(vision.cv2.CAP_PROP_FRAME_COUNT) == 20
    assert capture.get(vision.cv2.CAP_PROP_FPS) == 10
    capture.release()


def test_mpeg_browser_preview_is_converted_to_h264_mp4(tmp_path):
    source_path = tmp_path / "source.avi"
    writer = vision.cv2.VideoWriter(
        str(source_path),
        vision.cv2.VideoWriter_fourcc(*"XVID"),
        10,
        (64, 48),
    )
    assert writer.isOpened()
    for frame_number in range(20):
        writer.write(np.full((48, 64, 3), frame_number, dtype=np.uint8))
    writer.release()

    preview_bytes = vision.create_browser_preview(
        source_path.read_bytes(),
        "source.mpg",
    )
    preview_path = tmp_path / "preview.mp4"
    preview_path.write_bytes(preview_bytes)
    capture = vision.cv2.VideoCapture(str(preview_path))

    assert capture.isOpened()
    assert capture.get(vision.cv2.CAP_PROP_FRAME_COUNT) == 20
    capture.release()


def test_mp4_with_non_browser_codec_is_transcoded_to_h264(tmp_path):
    source_path = tmp_path / "source.mp4"
    writer = vision.cv2.VideoWriter(
        str(source_path),
        vision.cv2.VideoWriter_fourcc(*"mp4v"),
        10,
        (64, 48),
    )
    assert writer.isOpened()
    for frame_number in range(20):
        writer.write(np.full((48, 64, 3), frame_number, dtype=np.uint8))
    writer.release()

    preview_bytes = vision.create_browser_preview(
        source_path.read_bytes(),
        source_path.name,
    )
    preview_path = tmp_path / "preview.mp4"
    preview_path.write_bytes(preview_bytes)
    capture = vision.cv2.VideoCapture(str(preview_path))
    fourcc = int(capture.get(vision.cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> (8 * index)) & 0xFF) for index in range(4))

    assert capture.isOpened()
    assert codec.lower() in {"avc1", "avc3", "h264"}
    assert capture.get(vision.cv2.CAP_PROP_FRAME_COUNT) == 20
    capture.release()


def test_preview_uses_ffmpeg_h264_encoder_when_available(tmp_path, monkeypatch):
    source_path = tmp_path / "source.mp4"
    writer = vision.cv2.VideoWriter(
        str(source_path),
        vision.cv2.VideoWriter_fourcc(*"mp4v"),
        10,
        (64, 48),
    )
    assert writer.isOpened()
    for frame_number in range(20):
        writer.write(np.full((48, 64, 3), frame_number, dtype=np.uint8))
    writer.release()
    commands = []

    def fake_ffmpeg(command, **_kwargs):
        commands.append(command)
        Path(command[-1]).write_bytes(b"browser-compatible-preview")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(vision.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(vision.subprocess, "run", fake_ffmpeg)

    preview = vision.create_browser_preview(source_path.read_bytes(), source_path.name)

    assert preview == b"browser-compatible-preview"
    assert commands[0][commands[0].index("-c:v") + 1] == "libx264"
    assert commands[0][commands[0].index("-pix_fmt") + 1] == "yuv420p"
    assert commands[0][commands[0].index("-c:a") + 1] == "aac"
    assert "+faststart" in commands[0]


def test_h264_mp4_preview_is_not_reencoded(tmp_path):
    source_path = tmp_path / "source.mp4"
    writer = vision.cv2.VideoWriter(
        str(source_path),
        vision.cv2.VideoWriter_fourcc(*"avc1"),
        10,
        (64, 48),
    )
    assert writer.isOpened()
    for frame_number in range(20):
        writer.write(np.full((48, 64, 3), frame_number, dtype=np.uint8))
    writer.release()
    source_bytes = source_path.read_bytes()

    assert vision.create_browser_preview(source_bytes, source_path.name) == source_bytes


def test_gemini_frame_results_are_normalized_without_live_api_call(monkeypatch):
    class FakeInteractions:
        def create(self, **kwargs):
            assert kwargs["model"] == "gemini-index"
            assert kwargs["store"] is False
            assert kwargs["input"][1] == {
                "type": "text",
                "text": "Frame 1, video offset 4.5 seconds:",
            }
            assert "one concise sentence of at most 18 words" in (
                kwargs["input"][0]["text"]
            )
            assert "omit repeated scene-setting and unchanged background items" in (
                kwargs["input"][0]["text"]
            )
            assert "do not infer identity, intent, movement between samples" in (
                kwargs["input"][0]["text"]
            )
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

    observations = vision.analyze_sampled_frames(
        sampled, "test-key", model_name="gemini-index"
    )

    assert len(observations) == 1
    assert observations[0]["frame_id"] == "UPLOAD-001"
    assert observations[0]["offset_seconds"] == 4.5
    assert observations[0]["video_timestamp"] == "00:04"
    assert observations[0]["objects"] == ["person", "vehicle"]
    assert observations[0]["confidence"] == 0.87
    assert observations[0]["thumbnail"] == b"sample-frame"


def test_gemini_frame_batches_run_in_parallel_and_keep_video_order(
    monkeypatch, caplog
):
    caplog.set_level("INFO")
    batch_sizes = []
    concurrent_calls = Barrier(3)

    class FakeInteractions:
        def create(self, **kwargs):
            concurrent_calls.wait(timeout=3)
            frame_prompts = [
                item["text"]
                for item in kwargs["input"]
                if item["type"] == "text"
                and item["text"].startswith("Frame ")
            ]
            batch_sizes.append(len(frame_prompts))
            observations = []
            for frame_prompt in frame_prompts:
                offset = frame_prompt.split("video offset ", 1)[1].split()[0]
                observations.append(
                    {
                        "description": f"Observed at {offset}",
                        "objects": [],
                        "activity": "observed",
                        "confidence": 0.8,
                    }
                )
            return SimpleNamespace(
                output_text=json.dumps({"observations": observations})
            )

    monkeypatch.setattr(
        vision.genai,
        "Client",
        lambda api_key: SimpleNamespace(interactions=FakeInteractions()),
    )
    samples = [
        {"offset_seconds": float(offset), "image_bytes": b"sample"}
        for offset in range(0, 45, 5)
    ]

    observations = vision.analyze_sampled_frames(samples, "test-key")

    assert sorted(batch_sizes) == [1, 4, 4]
    assert [frame["offset_seconds"] for frame in observations] == list(
        map(float, range(0, 45, 5))
    )
    assert [frame["frame_id"] for frame in observations] == [
        f"UPLOAD-{index:03}" for index in range(1, 10)
    ]
    assert "Frame-index Gemini analysis started: 9 samples, 3 batches" in caplog.text
    assert caplog.text.count("Frame-index Gemini batch") == 6
    assert "Frame-index Gemini analysis completed: 9 sample observations." in (
        caplog.text
    )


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


def test_frame_description_is_one_sentence_and_at_most_eighteen_words():
    description = (
        "At night, a grey car is stopped near the storefront while a person stands "
        "beside its open driver-side door. The scene includes umbrellas and signs."
    )

    concise = vision._concise_frame_description(description)

    assert len(concise.rstrip("…").split()) <= 18
    assert "The scene includes" not in concise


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
            "frame_id": "FRAME-001",
            "timestamp": "2025-01-01 00:01:00",
            "video_timestamp": "00:00:02.000",
            "offset_seconds": 2.0,
            "location": "main gate",
            "objects": ["person"],
            "altitude_m": 12,
            "position_x_m": 1,
            "position_y_m": 2,
            "description": "A person is visible near a gate.",
        }
    ]

    events = [
        {
            "first_observed_timestamp": "00:00:02.000",
            "last_observed_timestamp": "00:00:05.500",
            "description": "A person enters the area.",
        }
    ]
    assert vision.summarize_observations(frames, "test-key", events=events) == (
        "A person is visible in sampled frames."
    )
    assert vision.answer_with_context(
        "What is visible?", frames, "test-key", events=events
    ) == "A person is visible in sampled frames."
    assert len(calls) == 2
    assert all(call["model"] == vision.MODEL_NAME for call in calls)
    assert all(call["store"] is False for call in calls)
    follow_up_prompt = calls[1]["input"]
    assert "Answer only what the user asks" in follow_up_prompt
    assert "Do not add unsolicited caveats" in follow_up_prompt
    assert "do not imply continuous activity" in follow_up_prompt.lower()
    assert "FRAME-001 at video offset 00:02" in follow_up_prompt
    assert "00:02–00:05 | normal | None | A person enters the area." in (
        follow_up_prompt
    )
    assert ".000" not in follow_up_prompt
    assert "Format video times as MM:SS without milliseconds." in follow_up_prompt
    assert "Do not infer presence, absence, movement, or activity at unsampled" in (
        follow_up_prompt
    )


def test_follow_up_formats_generated_video_timestamps(monkeypatch):
    class FakeInteractions:
        def create(self, **_kwargs):
            return SimpleNamespace(
                output_text=(
                    "A person appears at 00:00:25.000; simulated clock "
                    "2026-12-31T12:00:25.000."
                )
            )

    monkeypatch.setattr(
        vision.genai,
        "Client",
        lambda api_key: SimpleNamespace(interactions=FakeInteractions()),
    )

    answer = vision.answer_with_context(
        "When does the person appear?",
        [{"video_timestamp": "00:00:25.000", "offset_seconds": 25.0}],
        "test-key",
    )

    assert answer == (
        "A person appears at 00:25; simulated clock 2026-12-31T12:00:25.000."
    )


def video_analysis_payload():
    return {
        "summary": "A person is visible entering the monitored area.",
        "events": [
            {
                "event_id": "EV-1",
                "event_type": "vehicle_stop",
                "classification": "normal",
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
    }


def test_event_activity_accepts_and_preserves_free_text():
    payload = video_analysis_payload()
    payload["events"][0]["event_type"] = "Vehicle reverses into a parked car"

    analysis = vision.parse_video_analysis(json.dumps(payload), duration_seconds=10)

    assert analysis["events"][0]["event_type"] == (
        "Vehicle reverses into a parked car"
    )


def test_gemini_alert_classification_is_preserved_and_invalid_value_defaults_normal():
    payload = video_analysis_payload()
    payload["events"][0]["classification"] = "alert"

    alert_analysis = vision.parse_video_analysis(
        json.dumps(payload), duration_seconds=10
    )
    assert alert_analysis["events"][0]["classification"] == "alert"

    payload["events"][0]["classification"] = "urgent"
    normal_analysis = vision.parse_video_analysis(
        json.dumps(payload), duration_seconds=10
    )
    assert normal_analysis["events"][0]["classification"] == "normal"
    assert "treated as normal" in normal_analysis["warnings"][0]


def test_event_duration_is_limited_to_observed_interval_without_warning():
    payload = video_analysis_payload()
    payload["events"].append(
        {
            **payload["events"][0],
            "event_id": "EV-2",
            "first_observed_seconds": 8.2,
            "last_observed_seconds": 9.1,
            "estimated_duration_seconds": 120,
            "supporting_timestamps_seconds": [8.2, 9.1],
        }
    )

    analysis = vision.parse_video_analysis(json.dumps(payload), duration_seconds=10)

    assert analysis["events"][0]["estimated_duration_seconds"] == 5
    assert analysis["events"][1]["estimated_duration_seconds"] == pytest.approx(0.9)
    assert "warnings" not in analysis


@pytest.mark.parametrize(
    ("filename", "expected_mime"),
    [
        ("patrol.mp4", "video/mp4"),
        ("patrol.avi", "video/x-msvideo"),
        ("patrol.mpg", "video/mpeg"),
    ],
)
def test_native_video_upload_waits_analyzes_temporally_and_deletes_remote_file(
    monkeypatch, filename, expected_mime
):
    payload = json.dumps(video_analysis_payload(), separators=(",", ":"))
    upload_paths = []
    deleted_files = []
    interaction_requests = []
    file_polls = []
    deleted_interactions = []
    stream_closed = []
    provisional_events = []
    completion_reached = False
    uploaded_file = SimpleNamespace(
        name="files/video-1",
        uri="https://generativelanguage.googleapis.com/files/video-1",
        mime_type=expected_mime,
        state=SimpleNamespace(name="PROCESSING"),
    )
    active_file = SimpleNamespace(**{**vars(uploaded_file), "state": "ACTIVE"})

    class FakeFiles:
        def upload(self, *, file, config):
            upload_paths.append(Path(file))
            assert Path(file).is_file()
            assert Path(file).suffix == Path(filename).suffix
            assert config["mime_type"] == expected_mime
            return uploaded_file

        def get(self, *, name):
            file_polls.append(name)
            return active_file

        def delete(self, *, name):
            deleted_files.append(name)

    class FakeInteractions:
        def create(self, **kwargs):
            interaction_requests.append(kwargs)
            event_text = json.dumps(
                video_analysis_payload()["events"][0], separators=(",", ":")
            )
            event_start = payload.index(event_text)
            event_middle = event_start + len(event_text) // 2
            event_end = event_start + len(event_text)

            class FakeStream:
                def __iter__(self):
                    nonlocal completion_reached
                    yield {
                        "event_type": "interaction.created",
                        "interaction": {"id": "interaction-1"},
                    }
                    for fragment in (
                        payload[:event_middle],
                        payload[event_middle:event_end],
                        payload[event_end:],
                    ):
                        yield {
                            "event_type": "step.delta",
                            "delta": {"type": "text", "text": fragment},
                        }
                    completion_reached = True
                    yield {
                        "event_type": "interaction.completed",
                        "interaction": {
                            "id": "interaction-1",
                            "status": "completed",
                        },
                    }

                def close(self):
                    stream_closed.append(True)

            return FakeStream()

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
    analysis = vision.analyze_video(
        b"actual video bytes",
        filename,
        10.0,
        "test-key",
        poll_interval_seconds=0,
        model_name="gemini-test-video-model",
        event_callback=lambda event: provisional_events.append(
            (event, completion_reached)
        ),
    )

    assert file_polls == ["files/video-1"]
    assert deleted_interactions == ["interaction-1"]
    assert deleted_files == ["files/video-1"]
    assert stream_closed == [True]
    assert len(provisional_events) == 1
    assert provisional_events[0][0]["event_id"] == "EV-1"
    assert provisional_events[0][1] is False
    assert not upload_paths[0].exists()
    request = interaction_requests[0]
    assert request["model"] == "gemini-test-video-model"
    assert request["input"][0] == {
        "type": "video",
        "uri": uploaded_file.uri,
        "mime_type": expected_mime,
        "processing": "auto",
    }
    assert request["input"][1]["type"] == "text"
    assert "do not describe quiet frames" in request["input"][1]["text"]
    assert "one-sentence summary of the entire video" in request["input"][1]["text"]
    assert "Classify every event as either normal or alert" in request["input"][1]["text"]
    assert "burglary, arson" in request["input"][1]["text"]
    assert "shoplifting, stealing, and vandalism" in request["input"][1]["text"]
    assert "visible weapon discharge" in request["input"][1]["text"]
    assert "decoded clip duration is 10.000 seconds" in request["input"][1]["text"]
    event_schema = request["response_format"]["schema"]["properties"]["events"][
        "items"
    ]
    assert "summary" in request["response_format"]["schema"]["required"]
    assert "classification" in event_schema["required"]
    assert event_schema["properties"]["event_type"] == {"type": "string"}
    assert event_schema["properties"]["classification"]["enum"] == [
        "normal",
        "alert",
    ]
    assert "concise free-text activity label" in request["input"][1]["text"]
    assert "do not restrict it to a fixed category list" in request["input"][1]["text"]
    assert "frame_observations" not in request["response_format"]["schema"]["properties"]
    assert request["background"] is False
    assert request["stream"] is True
    assert request["store"] is True
    assert len(analysis["events"]) == 1
    assert analysis["summary"] == "A person is visible entering the monitored area."
    assert analysis["events"][0]["first_observed_timestamp"] == "00:02"
    assert analysis["events"][0]["classification"] == "normal"
    assert analysis["events"][0]["supporting_offsets_seconds"] == [2.0, 5.0, 7.0]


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
    with pytest.raises(ValueError, match="processing failed"):
        vision.analyze_video(
            b"mp4",
            "patrol.mp4",
            1.0,
            "test-key",
            poll_interval_seconds=0,
        )
    assert deleted == ["files/bad"]


def test_native_video_stream_failure_is_reported_and_remote_resources_are_deleted(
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
            return iter(
                [
                    {
                        "event_type": "interaction.created",
                        "interaction": {"id": "interaction-over-quota"},
                    },
                    {
                        "event_type": "error",
                        "error": {"code": "RESOURCE_EXHAUSTED"},
                    },
                ]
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
    with pytest.raises(ValueError, match="RESOURCE_EXHAUSTED"):
        vision.analyze_video(
            b"mp4",
            "patrol.mp4",
            1.0,
            "test-key",
            poll_interval_seconds=0,
        )

    assert deleted_interactions == ["interaction-over-quota"]
    assert deleted_files == ["files/over-quota"]


def test_temporal_response_skips_out_of_range_events_and_keeps_valid_events():
    payload = video_analysis_payload()
    invalid_start_event = {
        **payload["events"][0],
        "event_id": "EV-2",
        "first_observed_seconds": 114,
        "last_observed_seconds": 120,
        "supporting_timestamps_seconds": [114],
    }
    invalid_support_event = {
        **payload["events"][0],
        "event_id": "EV-3",
        "supporting_timestamps_seconds": [12],
    }
    payload["events"].extend([invalid_start_event, invalid_support_event])

    analysis = vision.parse_video_analysis(json.dumps(payload), duration_seconds=10)

    assert [event["event_id"] for event in analysis["events"]] == ["EV-1"]
    assert "warnings" not in analysis


def test_regular_index_samples_exist_even_when_no_events_are_detected():
    analysis = vision.parse_video_analysis(
        json.dumps({"summary": "No distinct activity is visible.", "events": []}),
        duration_seconds=10,
    )

    assert analysis == {
        "summary": "No distinct activity is visible.",
        "events": [],
    }
    assert vision.regular_sample_offsets(12.5) == [0.0, 10.0]
    samples = [
        {
            "offset_seconds": 0.0,
            "video_timestamp": "00:00:00.000",
            "description": "A gate is visible.",
            "objects": ["gate"],
            "activity": "stationary",
            "confidence": 0.8,
            "thumbnail": b"thumb0",
        },
        {
            "offset_seconds": 10.0,
            "video_timestamp": "00:00:05.000",
            "description": "The area remains visible.",
            "objects": [],
            "activity": "stationary",
            "confidence": 0.7,
            "thumbnail": b"thumb1",
        },
    ]

    frames = vision.create_indexed_frames(samples)

    assert len(frames) == 2
    assert frames[0]["event_ids"] == []
    assert frames[0]["video_timestamp"] == "00:00"
    assert frames[0]["thumbnail"] == b"thumb0"
    assert frames[0]["objects"] == ["gate"]
    assert frames[1]["description"] == "The area remains visible."


@pytest.mark.parametrize(
    ("duration", "interval", "expected"),
    [
        (22.0, 10.0, [0.0, 10.0, 20.0]),
        (3.0, 1.0, [0.0, 1.0, 2.0]),
        (2.5, 1.0, [0.0, 1.0, 2.0]),
        (0.5, 1.0, [0.0]),
    ],
)
def test_regular_sample_offsets_are_interval_based(duration, interval, expected):
    assert vision.regular_sample_offsets(duration, interval) == expected


@pytest.mark.parametrize(
    ("duration", "interval"),
    [(0, 1), (-1, 1), (10, 0), (float("inf"), 1)],
)
def test_regular_sample_offsets_reject_invalid_values(duration, interval):
    with pytest.raises(ValueError):
        vision.regular_sample_offsets(duration, interval)


def test_event_frame_association_and_telemetry_are_labeled_simulated():
    payload = vision.parse_video_analysis(
        json.dumps(video_analysis_payload()), duration_seconds=22
    )
    samples = [
        {
            "offset_seconds": offset,
            "description": f"Sample at {offset}.",
            "objects": ["car"],
            "activity": "stationary",
            "confidence": 0.8,
            "thumbnail": f"thumb{offset}".encode(),
        }
        for offset in vision.regular_sample_offsets(22)
    ]
    frames = vision.create_indexed_frames(samples)
    from datetime import datetime

    from src.drone_security.simulator import simulate_telemetry

    frames = simulate_telemetry(frames, datetime.fromisoformat("2026-12-30T00:00:00"))
    frames = vision.associate_events_to_frames(payload["events"], frames)
    events = vision.correlate_events_with_telemetry(payload["events"], frames)

    assert frames[0]["event_ids"] == ["EV-1"]
    assert frames[-1]["event_ids"] == []
    assert events[0]["associated_frame_ids"] == ["FRAME-001"]
    assert events[0]["simulated_telemetry"][0]["source"] == "Simulated"
    assert events[0]["simulated_telemetry"][0]["simulated_location"] == (
        "Docked camera"
    )
    assert events[0]["simulated_start_timestamp"] == "2026-12-30T00:00:02.000"
    assert "not visual observations" in events[0]["telemetry_note"]


def test_telemetry_correlation_omits_distant_frames_but_keeps_simulated_event_time():
    from datetime import datetime

    from src.drone_security.simulator import simulate_telemetry

    nearby_event = {
        "event_id": "EV-near",
        "event_type": "entry",
        "object_category": "person",
        "description": "A person enters the visible area.",
        "first_observed_offset_seconds": 0.0,
        "last_observed_offset_seconds": 5.0,
        "supporting_offsets_seconds": [0.0, 5.0],
        "confidence": 0.8,
        "location_zone": None,
    }
    frames = vision.create_indexed_frames(
        [
            {"offset_seconds": 0.0, "thumbnail": b"thumb"},
            {"offset_seconds": 5.0, "thumbnail": b"thumb"},
        ]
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
