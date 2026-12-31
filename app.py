from __future__ import annotations

import hashlib
import logging
import math
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from queue import Empty, Queue
from typing import Any, Callable

import pandas as pd
import streamlit as st
from google.genai.errors import APIError, ContinuationInterruptedError

from src.drone_security import video_sources
from src.drone_security.alerts import is_gemini_alert
from src.drone_security.index import FrameIndex
from src.drone_security.simulator import simulate_telemetry
from src.drone_security.vision import (
    MODEL_NAME,
    analyze_video,
    answer_with_context,
    associate_events_to_frames,
    correlate_events_with_telemetry,
    create_indexed_frames,
    create_browser_preview,
    regular_sample_offsets,
    analyze_sampled_frames,
    extract_video_frames,
    get_video_duration,
)

logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="Drone Security Analyst Agent",
    page_icon=":material/security:",
    layout="wide",
)

CHOOSE_SAMPLE_ID = "Select a sample video"
MAX_VIDEO_DURATION_SECONDS = 60

st.markdown(
    """
    <style>
    .block-container { max-width: 1100px; padding-top: 2rem; }
    [data-testid="stToolbar"] { display: none; }
    [data-testid="stElementToolbar"] { display: none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_api_key() -> str:
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except (FileNotFoundError, KeyError):
        return ""


def get_model_name() -> str:
    environment_model = os.getenv("GEMINI_MODEL", "").strip()
    if environment_model:
        return environment_model
    try:
        return str(st.secrets.get("GEMINI_MODEL", MODEL_NAME)).strip() or MODEL_NAME
    except (FileNotFoundError, KeyError):
        return MODEL_NAME


def get_index() -> FrameIndex:
    if "frame_index" not in st.session_state:
        st.session_state.frame_index = FrameIndex()
    return st.session_state.frame_index


def build_interval_frame_index(
    video_bytes: bytes,
    source_name: str,
    duration_seconds: float,
    api_key: str,
    model_name: str,
) -> list[dict[str, Any]]:
    sample_offsets = regular_sample_offsets(duration_seconds)
    logger.info(
        "Frame indexing started: %d samples at five-second intervals for a %.1f-second clip.",
        len(sample_offsets),
        duration_seconds,
    )
    sampled_frames = extract_video_frames(
        video_bytes,
        source_name,
        offsets_seconds=sample_offsets,
    )
    logger.info(
        "Frame indexing extraction completed: %d thumbnails ready.",
        len(sampled_frames),
    )
    frame_observations = analyze_sampled_frames(
        sampled_frames,
        api_key,
        model_name=model_name,
    )
    visual_frames = create_indexed_frames(frame_observations)
    logger.info(
        "Frame indexing completed: %d timestamped records ready.",
        len(visual_frames),
    )
    return visual_frames


@st.cache_data(ttl=60, show_spinner="Loading sample video list…")
def get_sample_video_catalog(
    dataset_root: str,
) -> tuple[video_sources.AnomalyVideo, ...]:
    return video_sources.list_sample_videos(dataset_root)


def initialize_session() -> None:
    if "active_frames" not in st.session_state:
        st.session_state.active_frames = []
    if "active_events" not in st.session_state:
        st.session_state.active_events = []
    if "active_video_summary" not in st.session_state:
        st.session_state.active_video_summary = ""
    if "active_analysis_warnings" not in st.session_state:
        st.session_state.active_analysis_warnings = []
    if "active_analysis_source_key" not in st.session_state:
        st.session_state.active_analysis_source_key = None
    if "analyst_qa_history" not in st.session_state:
        st.session_state.analyst_qa_history = []
    if "video_analysis_cache" not in st.session_state:
        st.session_state.video_analysis_cache = {}
    if "video_source_cache" not in st.session_state:
        st.session_state.video_source_cache = None
    if "chosen_video_payload" not in st.session_state:
        st.session_state.chosen_video_payload = None
    if "frame_index" not in st.session_state:
        get_index().replace_frames([])
        get_index().replace_events([])


def render_frame_image(frame: dict[str, Any]) -> None:
    thumbnail = frame.get("thumbnail")
    if thumbnail:
        st.image(thumbnail, width=360)


@st.dialog("Sampled frame", width="small")
def show_frame_preview_dialog(frame: dict[str, Any]) -> None:
    st.caption(frame.get("video_timestamp", "Timestamp unavailable"))
    render_frame_image(frame)
    if not frame.get("thumbnail"):
        st.info("No thumbnail is available for this sample.")
    if frame.get("description"):
        st.write(frame["description"])


def get_cached_video_source(
    source_key: str,
    filename: str,
    load_video: Callable[[], bytes],
) -> tuple[bytes, bytes]:
    cached_source = st.session_state.video_source_cache
    if cached_source and cached_source["key"] == source_key:
        if cached_source.get("preview_fallback"):
            st.warning(
                "This server could not transcode the video preview. The original "
                "video is available for analysis, though browser playback may not work."
            )
        return cached_source["video"], cached_source["preview"]

    with st.spinner("Loading video…"):
        video_bytes = load_video()
        preview_fallback = False
        try:
            preview_bytes = create_browser_preview(video_bytes, filename)
        except ValueError as exc:
            logger.warning(
                "Could not transcode the browser preview for %s; using original video: %s",
                filename,
                exc,
            )
            preview_bytes = video_bytes
            preview_fallback = True
    st.session_state.video_source_cache = {
        "key": source_key,
        "video": video_bytes,
        "preview": preview_bytes,
        "preview_fallback": preview_fallback,
    }
    if preview_fallback:
        st.warning(
            "This server could not transcode the video preview. The original video "
            "is available for analysis, though browser playback may not work."
        )
    return video_bytes, preview_bytes


def store_selected_video() -> None:
    selected_file = st.session_state.get("video_file_picker")
    if selected_file is not None:
        st.session_state.chosen_video_payload = {
            "filename": selected_file.name,
            "video_bytes": selected_file.getvalue(),
        }


def video_source_panel() -> None:
    source_name = ""
    video_bytes = None
    preview_bytes = None
    source_key = ""
    if st.session_state.get("video_source_mode") == "From Finder / File Explorer":
        st.session_state.video_source_mode = "Upload video"
    source_mode = st.radio(
        "Video source",
        ["Browse video collections", "Upload video"],
        horizontal=True,
        key="video_source_mode",
    )
    if source_mode == "Upload video":
        file_column, analyze_column = st.columns([5, 1])
        selected_upload = st.session_state.chosen_video_payload
        with file_column:
            if selected_upload is None:
                selected_file = st.file_uploader(
                    "Choose a video",
                    type=["mp4", "avi", "mpg", "mpeg"],
                    accept_multiple_files=False,
                    help=(
                        "Choose a standalone video file. Bundled samples are "
                        "available under Browse video collections."
                    ),
                    key="video_file_picker",
                    on_change=store_selected_video,
                )
                if selected_file is not None:
                    selected_upload = {
                        "filename": selected_file.name,
                        "video_bytes": selected_file.getvalue(),
                    }
                    st.session_state.chosen_video_payload = selected_upload
                    st.rerun()
            else:
                st.text(f"Selected video: {selected_upload['filename']}")
                replace_video = st.button(
                    "Replace video",
                    key="replace_selected_video",
                )
                if replace_video:
                    st.session_state.chosen_video_payload = None
                    st.rerun()

        if selected_upload is not None:
            source_name = selected_upload["filename"]
            uploaded_bytes = selected_upload["video_bytes"]
            digest = hashlib.sha256(
                source_name.encode("utf-8") + b"\0" + uploaded_bytes
            ).hexdigest()
            source_key = f"upload:first-{MAX_VIDEO_DURATION_SECONDS}s:{digest}"
            try:
                video_bytes, preview_bytes = get_cached_video_source(
                    source_key,
                    source_name,
                    lambda: video_sources.prepare_uploaded_video(
                        uploaded_bytes,
                        source_name,
                        max_duration_seconds=MAX_VIDEO_DURATION_SECONDS,
                    ),
                )
            except (OSError, ValueError, TimeoutError) as exc:
                st.error(f"Could not prepare the selected video: {exc}")
        else:
            st.session_state.video_source_cache = None
    else:
        video_column, analyze_column = st.columns([5, 1])
        try:
            dataset_root = video_sources.get_sample_videos_root()
            catalog = get_sample_video_catalog(str(dataset_root))
        except ValueError as exc:
            catalog = ()
            st.error(f"Sample video folder unavailable: {exc}")

        if not catalog:
            st.info(
                "Add supported video files directly to the "
                "sample_videos folder to make them available here."
            )

        videos_by_filename = {video.filename: video for video in catalog}
        video_options = [CHOOSE_SAMPLE_ID, *videos_by_filename]
        with video_column:
            choice = st.selectbox(
                "Sample video",
                video_options,
                disabled=not catalog,
                key="sample_video_selection",
            )
        selected_video = videos_by_filename.get(choice)
        if selected_video is not None:
            source_name = selected_video.filename
            source_key = (
                f"sample:first-{MAX_VIDEO_DURATION_SECONDS}s:"
                f"{selected_video.source_id}"
            )
            try:
                video_bytes, preview_bytes = get_cached_video_source(
                    source_key,
                    source_name,
                    lambda: video_sources.load_anomaly_video(
                        selected_video,
                        max_duration_seconds=MAX_VIDEO_DURATION_SECONDS,
                    ),
                )
            except (OSError, ValueError, TimeoutError) as exc:
                st.error(f"Could not prepare the selected video: {exc}")
        else:
            st.session_state.video_source_cache = None
    with analyze_column:
        analyze_clicked = st.button(
            "Analyze",
            type="primary",
            disabled=not video_bytes,
        )

    activity_placeholder = None
    summary_placeholder = None
    selected_event_start = None
    analysis_succeeded = False
    if preview_bytes:
        video_display_column, activity_column = st.columns([1, 1])
        with activity_column:
            activity_placeholder = st.empty()
            if analyze_clicked:
                activity_placeholder.info("Analyzing video…")
            else:
                with activity_placeholder.container():
                    selected_event_start = render_activity_log(source_key)
        with video_display_column:
            st.video(
                preview_bytes,
                format="video/mp4",
                start_time=selected_event_start or 0,
                width=480,
            )
            summary_placeholder = st.empty()
            if not analyze_clicked:
                with summary_placeholder.container():
                    render_video_summary(source_key)

    if analyze_clicked:
        st.session_state.active_frames = []
        st.session_state.active_events = []
        st.session_state.active_video_summary = ""
        st.session_state.active_analysis_warnings = []
        st.session_state.active_analysis_source_key = None
        get_index().replace_frames([])
        get_index().replace_events([])
        api_key = get_api_key()
        if not api_key:
            st.error("Analysis unavailable.")
        else:
            try:
                analysis_cache = st.session_state.video_analysis_cache
                cache_key = f"interval-index-v4:{source_key}"
                if cache_key in analysis_cache:
                    cached_analysis = analysis_cache[cache_key]
                    visual_frames = cached_analysis["frames"]
                    video_events = cached_analysis["events"]
                    analysis_warnings = cached_analysis.get("warnings", [])
                    video_summary = cached_analysis["summary"]
                else:
                    with st.status("Analyzing video…", expanded=False) as status:
                        duration_seconds = get_video_duration(
                            video_bytes,
                            source_name,
                        )
                        model_name = get_model_name()
                        status.update(
                            label="Video events and frame index running…",
                            state="running",
                        )
                        stream_updates: Queue[dict[str, Any]] = Queue()
                        streamed_video_events: list[dict[str, Any]] = []

                        def report_video_progress(message: str) -> None:
                            logger.info("Native video analysis: %s", message)

                        def report_video_event(event: dict[str, Any]) -> None:
                            stream_updates.put(event)

                        def render_stream_updates() -> None:
                            while True:
                                try:
                                    event = stream_updates.get_nowait()
                                except Empty:
                                    return
                                streamed_video_events.append(event)
                                if activity_placeholder:
                                    with activity_placeholder.container():
                                        render_streamed_events(streamed_video_events)

                        with ThreadPoolExecutor(max_workers=2) as executor:
                            video_future = executor.submit(
                                analyze_video,
                                video_bytes,
                                source_name,
                                duration_seconds,
                                api_key,
                                model_name=model_name,
                                progress_callback=report_video_progress,
                                event_callback=report_video_event,
                            )
                            index_future = executor.submit(
                                build_interval_frame_index,
                                video_bytes,
                                source_name,
                                duration_seconds,
                                api_key,
                                model_name,
                            )
                            pending = {
                                video_future: "video",
                                index_future: "index",
                            }
                            while pending:
                                completed, _ = wait(
                                    pending,
                                    timeout=0.5,
                                    return_when=FIRST_COMPLETED,
                                )
                                render_stream_updates()
                                for future in completed:
                                    stage = pending.pop(future)
                                    if stage == "video":
                                        analysis = future.result()
                                        status.update(
                                            label=(
                                                "Video events complete · Frame indexing "
                                                "running…"
                                                if pending
                                                else "Video events and frame index complete."
                                            ),
                                            state="running",
                                        )
                                    else:
                                        visual_frames = future.result()
                                        status.update(
                                            label=(
                                                "Frame index complete · Video events "
                                                "running…"
                                                if pending
                                                else "Video events and frame index complete."
                                            ),
                                            state="running",
                                        )
                                render_stream_updates()
                            render_stream_updates()
                        video_events = analysis["events"]
                        video_summary = analysis["summary"]
                        analysis_warnings = analysis.get("warnings", [])
                        analysis_cache[cache_key] = {
                            "frames": visual_frames,
                            "events": video_events,
                            "summary": video_summary,
                            "warnings": analysis_warnings,
                        }
                        while len(analysis_cache) > 3:
                            analysis_cache.pop(next(iter(analysis_cache)))
                        status.update(
                            label="Complete",
                            state="complete",
                            expanded=False,
                        )

                frames = simulate_telemetry(visual_frames, datetime.now())
                frames = associate_events_to_frames(video_events, frames)
                events = correlate_events_with_telemetry(video_events, frames)
                get_index().replace_frames(frames)
                get_index().replace_events(events)
                st.session_state.active_frames = frames
                st.session_state.active_events = events
                st.session_state.active_video_summary = video_summary
                st.session_state.active_analysis_warnings = analysis_warnings
                st.session_state.active_analysis_source_key = source_key
                analysis_succeeded = True
            except (
                ValueError,
                TimeoutError,
                APIError,
                ContinuationInterruptedError,
            ) as exc:
                logger.exception("Video analysis or frame indexing failed.")
                st.error(f"Analysis failed: {exc}")

    if analyze_clicked and analysis_succeeded:
        if activity_placeholder:
            with activity_placeholder.container():
                render_activity_log(source_key)
        else:
            selected_event_start = render_activity_log(source_key)
        if summary_placeholder:
            with summary_placeholder.container():
                render_video_summary(source_key)
    elif not preview_bytes and not analyze_clicked:
        render_activity_log(source_key)
    render_indexed_frame_tools(source_key)


def build_activity_rows(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in events:
        start = float(event["first_observed_offset_seconds"])
        rows.append(
            {
                "_sort_offset": start,
                "Start time": format_video_time(start),
                "End time": format_video_time(
                    float(event["last_observed_offset_seconds"])
                ),
                "Type": "ALERT" if is_gemini_alert(event) else "LOG",
                "Object": event["object_category"],
                "Activity": event["event_type"].replace("_", " "),
                "Duration": f"{event['estimated_duration_seconds']:g}s",
            }
        )

    rows.sort(key=lambda row: row["_sort_offset"])
    return [
        {key: value for key, value in row.items() if key != "_sort_offset"}
        for row in rows
    ]


def render_streamed_events(events: list[dict[str, Any]]) -> None:
    st.caption(f"Live events · {len(events)} found so far")
    st.dataframe(
        pd.DataFrame(build_activity_rows(events)).style.apply(
            style_activity_row,
            axis=1,
        ),
        hide_index=True,
        use_container_width=True,
    )


def format_video_time(offset_seconds: float) -> str:
    total_seconds = int(offset_seconds)
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"


def style_activity_row(
    row: pd.Series,
    selected_row: int | None = None,
) -> list[str]:
    if row.name == selected_row:
        return [
            "background-color: #dbeafe; color: #172554; "
            "border-top: 2px solid #2563eb; "
            "border-bottom: 2px solid #2563eb; "
            "white-space: normal; overflow-wrap: anywhere;"
            for _ in row
        ]
    background, foreground = (
        ("#e8f5e9", "#1b5e20")
        if row["Type"] == "LOG"
        else ("#ffebee", "#b71c1c")
    )
    return [
        f"background-color: {background}; color: {foreground}; "
        "white-space: normal; overflow-wrap: anywhere;"
        for _ in row
    ]


def render_frame_index_table(
    frames: list[dict[str, Any]],
    source_key: str,
) -> None:
    headers = st.columns([0.55, 0.9, 1.05, 3.8, 0.65])
    for column, heading in zip(
        headers, ("Frame ID", "Timestamp", "Objects", "Description", "View")
    ):
        column.markdown(f"**{heading}**")

    for index, frame in enumerate(frames, start=1):
        columns = st.columns([0.55, 0.9, 1.05, 3.8, 0.65])
        columns[0].write(index)
        offset = float(frame.get("offset_seconds", 0.0))
        minutes, seconds = divmod(max(0, int(offset)), 60)
        columns[1].write(f"{minutes:02}:{seconds:02}")
        objects = frame.get("objects", [])
        columns[2].write(", ".join(objects) if objects else "None")
        columns[3].write(frame.get("description") or "No description available.")
        frame_id = str(frame.get("frame_id", index))
        if columns[4].button(
            " ",
            icon=":material/visibility:",
            help="View sampled frame",
            key=f"view_frame:{source_key}:{frame_id}",
            type="tertiary",
            width="content",
            size="small",
        ):
            show_frame_preview_dialog(frame)
        if index < len(frames):
            st.divider()


def render_activity_log(source_key: str) -> float | None:
    if not source_key:
        return None
    if st.session_state.active_analysis_source_key != source_key:
        st.info("Select Analyze to view detected events.")
        return None
    events = st.session_state.active_events
    frames = st.session_state.active_frames
    for warning in st.session_state.active_analysis_warnings:
        st.warning(warning)

    activity_rows = build_activity_rows(events)
    if activity_rows:
        st.subheader("Activity log")
        activity_table = pd.DataFrame(activity_rows)
        dataframe_key = f"activity_log:{source_key}"
        selection_state = st.session_state.get(dataframe_key, {})
        selected_cells = (
            selection_state.get("selection", {}).get("cells", [])
            if selection_state
            else []
        )
        selected_row = selected_cells[0][0] if selected_cells else None
        selected = st.dataframe(
            activity_table.style.apply(
                lambda row: style_activity_row(row, selected_row),
                axis=1,
            ),
            hide_index=True,
            width="stretch",
            height=40 + activity_log_row_height(activity_rows) * len(activity_rows),
            row_height=activity_log_row_height(activity_rows),
            on_select="rerun",
            selection_mode="single-cell",
            key=dataframe_key,
        )
        st.caption("Click an event to jump to its start time.")
        if selected.selection.cells:
            sorted_events = sorted(
                events,
                key=lambda event: float(event["first_observed_offset_seconds"]),
            )
            selected_index = selected.selection.cells[0][0]
            if selected_index < len(sorted_events):
                return float(
                    sorted_events[selected_index]["first_observed_offset_seconds"]
                )
    elif not frames:
        st.info("No visual events were returned for this video.")
    return None


def activity_log_row_height(activity_rows: list[dict[str, Any]]) -> int:
    longest_cell = max(
        (
            len(str(row.get(column, "")))
            for row in activity_rows
            for column in ("Object", "Activity")
        ),
        default=0,
    )
    wrapped_lines = max(1, math.ceil(longest_cell / 36))
    return max(48, wrapped_lines * 24)


def render_video_summary(source_key: str) -> None:
    if (
        source_key
        and st.session_state.active_analysis_source_key == source_key
        and st.session_state.active_video_summary
    ):
        st.markdown("**Video summary**")
        st.write(st.session_state.active_video_summary)


def render_indexed_frame_tools(source_key: str) -> None:
    if (
        not source_key
        or st.session_state.active_analysis_source_key != source_key
    ):
        return
    frames = st.session_state.active_frames
    if frames:
        st.subheader(f"Frame index · {len(frames)} samples")
        render_frame_index_table(frames, source_key)

        st.subheader("Ask about video")
        with st.form("indexed_frame_question_form", clear_on_submit=True):
            question = st.text_input(
                "Question",
                placeholder="What is visible around 00:00:20?",
            )
            submitted = st.form_submit_button("Ask analyst")
        if submitted:
            if not question.strip():
                st.error("Enter a question about the indexed video.")
            else:
                api_key = get_api_key()
                if not api_key:
                    st.error("Ask Analyst requires GEMINI_API_KEY.")
                else:
                    try:
                        with st.spinner("Checking indexed video evidence…"):
                            answer = answer_with_context(
                                question.strip(),
                                get_index().search(),
                                api_key,
                                events=get_index().search_events(),
                                model_name=get_model_name(),
                            )
                        st.session_state.analyst_qa_history.append(
                            {
                                "source_key": source_key,
                                "question": question.strip(),
                                "answer": answer,
                            }
                        )
                    except (APIError, TimeoutError, ValueError) as exc:
                        st.error(f"Could not answer from the index: {exc}")

        for item in reversed(st.session_state.analyst_qa_history):
            if item["source_key"] == source_key:
                with st.container(border=True):
                    st.markdown("**Question**")
                    st.write(item["question"])
                    st.markdown("**Answer**")
                    st.write(item["answer"])


st.title("Drone Security Analyst Agent")
initialize_session()
video_source_panel()
