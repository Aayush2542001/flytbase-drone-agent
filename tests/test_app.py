from pathlib import Path
from threading import Event

import streamlit as st
from streamlit.testing.v1 import AppTest

from src.drone_security import video_sources, vision

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def select_sample_video(app, sample):
    app.radio[0].set_value("Browse video collections").run()
    app.selectbox[0].set_value(sample.filename).run()


def sample_video(filename):
    return video_sources.AnomalyVideo(
        source_id=filename,
        category="Samples",
        filename=filename,
        path=PROJECT_ROOT / "sample_videos" / filename,
    )


def mock_sample_video_catalog(monkeypatch, sample):
    monkeypatch.setattr(
        video_sources, "get_sample_videos_root", lambda: sample.path.parent
    )
    monkeypatch.setattr(
        video_sources, "list_sample_videos", lambda _root: (sample,)
    )


def test_sample_browser_is_the_default_video_source():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()

    assert not app.exception
    assert app.radio[0].options == ["Browse video collections", "Upload video"]
    assert app.radio[0].value == "Browse video collections"
    assert app.selectbox[0].label == "Sample video"
    app.radio[0].set_value("Upload video").run()
    assert app.file_uploader[0].label == "Choose a video"
    assert not app.file_uploader[0].accept_multiple_files
    assert app.button[0].disabled


def test_src_package_resolves_sample_video_helpers_from_workspace():
    import src

    assert Path(src.__file__).resolve() == PROJECT_ROOT / "src" / "__init__.py"
    assert video_sources.__file__ == str(
        PROJECT_ROOT / "src" / "drone_security" / "video_sources.py"
    )
    assert callable(video_sources.get_sample_videos_root)


def test_selected_file_is_prepared_and_analyzed(monkeypatch):
    st.cache_data.clear()
    preparation_calls = []
    analysis_calls = []
    streamed_event_updates = []
    native_analysis_started = Event()
    frame_index_started = Event()

    def prepare_video(video_bytes, filename, *, max_duration_seconds):
        preparation_calls.append((video_bytes, filename, max_duration_seconds))
        return b"first-minute-video"

    def analyze_selected_video(
        video_bytes,
        filename,
        duration_seconds,
        api_key,
        **kwargs,
    ):
        analysis_calls.append((video_bytes, filename, duration_seconds, api_key))
        native_analysis_started.set()
        assert frame_index_started.wait(timeout=1.5)
        event_callback = kwargs.get("event_callback")
        if event_callback:
            event_callback(
                {
                    "event_id": "EV-1",
                    "event_type": "vehicle stops",
                    "classification": "normal",
                    "object_category": "car",
                    "first_observed_offset_seconds": 1.0,
                    "last_observed_offset_seconds": 2.0,
                    "estimated_duration_seconds": 1.0,
                }
            )
            streamed_event_updates.append(True)
        return {
            "summary": "A road accident is visible.",
            "events": [
                {
                    "event_id": "EV-1",
                    "event_type": "vehicle_stop",
                    "classification": "normal",
                    "object_category": "car",
                    "description": "A car stops near the road.",
                    "first_observed_timestamp": "00:00:01.000",
                    "last_observed_timestamp": "00:00:02.000",
                    "estimated_duration_seconds": 1.0,
                    "location_zone": None,
                    "observations": [],
                    "confidence": 0.8,
                    "supporting_timestamps": ["00:00:01.000"],
                    "supporting_offsets_seconds": [1.0],
                    "first_observed_offset_seconds": 1.0,
                    "last_observed_offset_seconds": 2.0,
                }
            ],
        }

    def describe_samples(samples, _api_key, **_kwargs):
        frame_index_started.set()
        assert native_analysis_started.wait(timeout=1.5)
        return [
            {
                "offset_seconds": sample["offset_seconds"],
                "description": "A sampled frame.",
                "objects": [],
                "activity": "observed",
                "confidence": 0.8,
                "thumbnail": None,
            }
            for sample in samples
        ]

    monkeypatch.setattr(video_sources, "prepare_uploaded_video", prepare_video)

    def fail_preview_transcode(*_args):
        raise ValueError("H.264 encoding is unavailable.")

    monkeypatch.setattr(vision, "create_browser_preview", fail_preview_transcode)
    monkeypatch.setattr(vision, "get_video_duration", lambda *_args: 3.0)
    monkeypatch.setattr(vision, "analyze_video", analyze_selected_video)
    monkeypatch.setattr(
        vision,
        "extract_video_frames",
        lambda _bytes, _name, *, offsets_seconds: [
            {"offset_seconds": offset, "image_bytes": b"sample"}
            for offset in offsets_seconds
        ],
    )
    monkeypatch.setattr(
        vision,
        "analyze_sampled_frames",
        describe_samples,
    )
    monkeypatch.setattr(st, "secrets", {"GEMINI_API_KEY": "test-key"})

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
    app.radio[0].set_value("Upload video").run()
    app.file_uploader[0].set_value(
        ("RoadAccidents032_x264.mp4", b"selected-file-bytes", "video/mp4")
    ).run()

    assert not app.exception
    assert app.radio[0].value == "Upload video"
    assert not app.file_uploader
    assert "Replace video" in [button.label for button in app.button]
    assert preparation_calls == [
        (b"selected-file-bytes", "RoadAccidents032_x264.mp4", 60)
    ]
    assert any(
        "original video is available for analysis" in item.value
        for item in app.warning
    )
    assert not app.error
    assert len(app.get("video")) == 1
    analyze_button = next(button for button in app.button if button.label == "Analyze")
    assert not analyze_button.disabled

    analyze_button.click().run()

    assert not app.exception
    assert analysis_calls == [
        (b"first-minute-video", "RoadAccidents032_x264.mp4", 3.0, "test-key")
    ]
    assert streamed_event_updates == [True]
    assert len(app.dataframe) == 1
    assert app.dataframe[0].value["Type"].tolist() == ["LOG"]
    assert app.session_state["active_events"][0]["event_id"] == "EV-1"
    assert app.session_state["active_frames"][0]["frame_id"] == "FRAME-001"
    replace_button = next(button for button in app.button if button.label == "Replace video")
    replace_button.click().run()

    assert not app.exception
    assert len(app.file_uploader) == 1


def test_sample_video_browser_lists_only_files_in_sample_folder(monkeypatch, tmp_path):
    st.cache_data.clear()
    sample_path = tmp_path / "sample-incident.mp4"
    sample_path.touch()
    (tmp_path / "sample-vehicle.mp4").touch()
    loaded_videos = []
    monkeypatch.setattr(video_sources, "get_sample_videos_root", lambda: tmp_path)
    monkeypatch.setattr(
        video_sources,
        "load_anomaly_video",
        lambda selected, *, max_duration_seconds: (
            loaded_videos.append((selected, max_duration_seconds)) or b"sample-mp4"
        ),
    )
    monkeypatch.setattr(vision, "create_browser_preview", lambda *_args: b"preview")

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
    app.radio[0].set_value("Browse video collections").run()

    assert not app.exception
    assert len(app.selectbox) == 1
    assert app.selectbox[0].label == "Sample video"
    assert app.selectbox[0].options == [
        "Select a sample video",
        "sample-incident.mp4",
        "sample-vehicle.mp4",
    ]
    assert not app.text_input
    app.selectbox[0].set_value("sample-incident.mp4").run()

    assert not app.exception
    assert not app.button[0].disabled
    assert loaded_videos[0][1] == 60


def test_video_remains_visible_after_analysis_button_is_clicked(monkeypatch):
    st.cache_data.clear()
    sample = sample_video("Abuse001_x264.mp4")
    mock_sample_video_catalog(monkeypatch, sample)
    monkeypatch.setattr(
        video_sources,
        "load_anomaly_video",
        lambda _sample, **_kwargs: b"combined",
    )
    monkeypatch.setattr(vision, "create_browser_preview", lambda *_args: b"preview")
    monkeypatch.setattr(vision, "get_video_duration", lambda *_args: 3.0)
    monkeypatch.setattr(
        vision,
        "extract_video_frames",
        lambda _bytes, _name, *, offsets_seconds: [
            {"offset_seconds": offset, "image_bytes": b"sample"}
            for offset in offsets_seconds
        ],
    )
    monkeypatch.setattr(
        vision,
        "analyze_sampled_frames",
        lambda samples, _api_key, **_kwargs: [
            {
                "offset_seconds": sample["offset_seconds"],
                "description": "No distinct activity is visible.",
                "objects": [],
                "activity": "stationary",
                "confidence": 0.7,
                "thumbnail": None,
            }
            for sample in samples
        ],
    )
    monkeypatch.setattr(
        vision,
        "analyze_video",
        lambda *_args, **_kwargs: {
            "summary": "No distinct activity is visible.",
            "events": [],
        },
    )
    monkeypatch.setattr(st, "secrets", {"GEMINI_API_KEY": "test-key"})

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
    select_sample_video(app, sample)
    assert len(app.get("video")) == 1

    app.button[0].click().run()

    assert not app.exception
    assert len(app.get("video")) == 1
    assert app.session_state["active_video_summary"] == "No distinct activity is visible."
    assert any(
        "No distinct activity is visible." in item.value
        for item in app.markdown
    )


def test_results_show_timed_log_alert_rows_and_answer_from_indexed_frames(
    monkeypatch,
):
    st.cache_data.clear()
    sample = sample_video("Abuse001_x264.mp4")
    mock_sample_video_catalog(monkeypatch, sample)
    monkeypatch.setattr(
        video_sources,
        "load_anomaly_video",
        lambda _sample, **_kwargs: b"combined",
    )
    monkeypatch.setattr(vision, "create_browser_preview", lambda *_args: b"preview")
    monkeypatch.setattr(st, "secrets", {"GEMINI_API_KEY": "test-key"})
    video_start_times = []
    original_video = st.video

    def record_video(*args, **kwargs):
        video_start_times.append(kwargs.get("start_time", 0))
        return original_video(*args, **kwargs)

    monkeypatch.setattr(st, "video", record_video)
    analyst_calls = []

    def fake_answer(question, frames, api_key, *, events, model_name=None):
        analyst_calls.append((question, frames, api_key, events, model_name))
        return "The index shows a person entering the gate."

    monkeypatch.setattr(vision, "answer_with_context", fake_answer)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()
    select_sample_video(app, sample)

    frame = {
        "frame_id": "FRAME-001",
        "timestamp": "2026-12-31T12:00:02",
        "video_timestamp": "00:00:02.000",
        "offset_seconds": 2.0,
        "location": "Docked camera",
        "altitude_m": 10.0,
        "position_x_m": 0.0,
        "position_y_m": 0.0,
        "description": "A person enters the area.",
        "visual_location": "Gate",
        "objects": ["person"],
        "event_ids": ["EV-1"],
        "activity": "entry",
        "confidence": 0.9,
        "source": "Gemini interval sample",
        "telemetry_source": "Simulated",
        "thumbnail": None,
    }
    event = {
        "event_id": "EV-1",
        "classification": "alert",
        "first_observed_timestamp": "00:00:02.000",
        "last_observed_timestamp": "00:00:03.000",
        "first_observed_offset_seconds": 2.0,
        "last_observed_offset_seconds": 3.0,
        "estimated_duration_seconds": 1.0,
        "object_category": "person",
        "event_type": (
            "A person enters through the north gate, walks around the parked vehicle, "
            "and remains near the storefront entrance"
        ),
        "description": "A person enters the gate.",
        "location_zone": "Gate",
        "observations": ["Person crossed the visible gate."],
        "confidence": 0.9,
        "associated_frame_ids": ["FRAME-001"],
        "simulated_telemetry": [],
    }
    source_key = f"sample:first-60s:{sample.source_id}"
    app.session_state["active_analysis_source_key"] = source_key
    app.session_state["active_frames"] = [frame]
    app.session_state["active_events"] = [event]
    app.session_state["active_video_summary"] = "A person enters the gate."
    app.session_state["active_analysis_warnings"] = []
    app.session_state["analyst_qa_history"] = [
        {
            "source_key": source_key,
            "question": "Older question",
            "answer": "Older answer",
        }
    ]
    app.session_state["frame_index"].replace_frames([frame])
    app.session_state["frame_index"].replace_events([event])
    app.run()

    assert not app.exception
    assert len(app.dataframe) == 1
    activity_rows = app.dataframe[0].value
    assert list(activity_rows.columns) == [
        "Start time",
        "End time",
        "Type",
        "Object",
        "Activity",
        "Duration",
    ]
    assert activity_rows["Type"].tolist() == ["ALERT"]
    assert activity_rows["Start time"].tolist() == ["00:02"]
    assert activity_rows["End time"].tolist() == ["00:03"]
    assert activity_rows["Activity"].tolist() == [
        "A person enters through the north gate, walks around the parked vehicle, "
        "and remains near the storefront entrance"
    ]
    assert app.dataframe[0].proto.row_height > 48
    assert "Click an event to jump to its start time." in [
        item.value for item in app.caption
    ]
    assert "Frame index · 1 samples" in [
        item.value for item in app.subheader
    ]
    assert all(
        heading in [item.value for item in app.markdown]
        for heading in ("**Frame ID**", "**Timestamp**", "**Objects**", "**Description**", "**View**")
    )
    rendered_markdown = [item.value for item in app.markdown]
    assert "00:02" in rendered_markdown
    assert "person" in rendered_markdown
    assert "A person enters the area." in rendered_markdown
    next(button for button in app.button if button.label == " ").click().run()
    assert not app.exception
    assert "No thumbnail is available for this sample." in [
        item.value for item in app.info
    ]
    assert not app.warning
    assert len(app.text_input) == 1
    assert "Ask about video" in [item.value for item in app.subheader]
    assert "Ask about the indexed video" not in [
        item.value for item in app.subheader
    ]

    app.session_state[f"activity_log:{source_key}"] = {
        "selection": {
            "rows": [],
            "columns": [],
            "cells": [[0, "Start time"]],
        }
    }
    app.run()

    assert not app.exception
    assert video_start_times[-1] == 2.0
    table_styles = app.dataframe[0].proto.arrow_data.styler.styles
    assert "background-color: #dbeafe" in table_styles
    assert all(f"row0_col{column}" in table_styles for column in range(6))

    app.text_input[0].set_value("What is visible at 00:00:02?")
    app.button[-1].click().run()

    assert not app.exception
    assert analyst_calls[0][0] == "What is visible at 00:00:02?"
    assert analyst_calls[0][1][0]["frame_id"] == "FRAME-001"
    assert analyst_calls[0][2] == "test-key"
    assert app.session_state["analyst_qa_history"][-1]["answer"] == (
        "The index shows a person entering the gate."
    )
    displayed_markdown = [item.value for item in app.markdown]
    assert displayed_markdown.index("What is visible at 00:00:02?") < (
        displayed_markdown.index("Older question")
    )
