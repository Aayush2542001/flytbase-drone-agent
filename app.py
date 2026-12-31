from __future__ import annotations

import hashlib
import os
from datetime import date, datetime, time, timedelta
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from google.genai.errors import APIError

from src.drone_security.alerts import evaluate_alerts
from src.drone_security.index import FrameIndex
from src.drone_security.simulator import simulate_telemetry
from src.drone_security.vision import (
    MODEL_NAME,
    analyze_video,
    associate_events_to_frames,
    answer_with_context,
    correlate_events_with_telemetry,
    create_indexed_frames,
    deterministic_answer,
    extract_video_frames,
    summarize_observations,
)


st.set_page_config(
    page_title="Aerial Watch | Drone Security Analyst",
    page_icon=":material/security:",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_VIDEO_DIR = PROJECT_ROOT / "assets" / "sample_videos"

st.markdown(
    """
    <style>
    .block-container { max-width: 1440px; padding-top: 2rem; }
    [data-testid="stAppViewContainer"] { background: #f4f7f9; color: #172b3a; }
    [data-testid="stSidebar"] { background: #eaf0f3; color: #172b3a; }
    .hero {
        padding: 1.4rem 1.7rem; border-radius: 18px; margin-bottom: 1.2rem;
        background: linear-gradient(115deg, #e1f3f5 0%, #e8f4ef 58%, #edf5f8 100%);
        border: 1px solid #c5e1e3;
    }
    .hero-kicker { color: #087f8c; text-transform: uppercase; letter-spacing: .14em;
        font-size: .73rem; font-weight: 700; }
    .hero h1 { margin: .25rem 0 .35rem; font-size: 2rem; }
    .hero p { color: #40596a; margin: 0; }
    .hero h1 { color: #172b3a; }
    .alert-card {
        padding: 1rem 1.1rem; border: 1px solid #edc7b5; border-left: 4px solid #c65b32;
        background: #fff5ef; border-radius: 12px; margin: .5rem 0;
        color: #442b20;
    }
    .soft-card { padding: .8rem 1rem; border: 1px solid #d5e0e6; border-radius: 12px;
        background: #ffffff; margin: .35rem 0; color: #172b3a; }
    .muted { color: #536978; font-size: .88rem; }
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


def initialize_session() -> None:
    if "active_frames" not in st.session_state:
        st.session_state.active_frames = []
    if "active_events" not in st.session_state:
        st.session_state.active_events = []
    if "active_alerts" not in st.session_state:
        st.session_state.active_alerts = []
    if "active_source" not in st.session_state:
        st.session_state.active_source = "No video processed"
    if "active_title" not in st.session_state:
        st.session_state.active_title = "Choose a video to begin"
    if "video_analysis_cache" not in st.session_state:
        st.session_state.video_analysis_cache = {}
    if "frame_index" not in st.session_state:
        get_index().replace_frames([])
        get_index().replace_events([])


def format_time(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).strftime("%b %d · %H:%M:%S")


def render_frame_image(frame: dict[str, Any]) -> None:
    thumbnail = frame.get("thumbnail")
    if thumbnail:
        st.image(thumbnail, width="stretch")


def sidebar_controls() -> None:
    with st.sidebar:
        st.markdown("## :material/radar: AERIAL WATCH")
        st.caption("Property intelligence console")
        st.divider()
        st.markdown("**PATROL STATUS**")
        st.markdown(
            f"<div class='soft-card'><b>● &nbsp;{st.session_state.active_source}</b><br>"
            f"<span class='muted'>{st.session_state.active_title}</span></div>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"{get_index().count()} frames · "
            f"{len(st.session_state.active_events)} events indexed"
        )
        api_key = get_api_key()
        if api_key:
            st.success("Gemini connected", icon=":material/auto_awesome:")
        else:
            st.caption("Gemini key not detected — video processing is unavailable.")
        if st.button("Clear processed patrol", width="stretch"):
            st.session_state.active_frames = []
            st.session_state.active_events = []
            st.session_state.active_alerts = []
            st.session_state.active_source = "No video processed"
            st.session_state.active_title = "Choose a video to begin"
            st.session_state.video_analysis_cache = {}
            st.session_state.pop("video_summary", None)
            st.session_state.pop("last_answer", None)
            get_index().replace_frames([])
            get_index().replace_events([])
            st.rerun()


def video_source_panel() -> None:
    st.subheader("Process a patrol video")
    st.write(
        "Choose a bundled sample or upload an MP4. Gemini analyzes the complete "
        "video for temporal events; representative thumbnails are retained for "
        "frame indexing and search."
    )
    sample_files = sorted(SAMPLE_VIDEO_DIR.glob("*.mp4")) if SAMPLE_VIDEO_DIR.exists() else []
    sample_names = [path.name for path in sample_files]
    source_options = [*sample_names, "Upload an MP4"]
    choice = st.selectbox(
        "Video source",
        source_options,
        format_func=lambda name: (
            "Upload an MP4 video" if name == "Upload an MP4" else Path(name).stem
        ),
    )
    selected_file = next((path for path in sample_files if path.name == choice), None)
    video_upload = None
    if selected_file is None:
        video_upload = st.file_uploader(
            "Upload an additional MP4",
            type=["mp4"],
            max_upload_size=200,
            help="The uploaded video is processed for this session and is not stored in the repository.",
        )
    else:
        size_mb = selected_file.stat().st_size / (1024 * 1024)
        st.caption(f"Bundled sample · {size_mb:.1f} MB")
    st.caption(
        "Gemini receives the complete video. Up to 12 representative frames are "
        "also sampled locally for thumbnails and searchable frame observations. "
        "Recently analyzed videos reuse their results and thumbnails in this session; "
        "the sample interval applies when a video is first analyzed."
    )

    controls = st.columns(3)
    interval = controls[0].slider("Target sample interval (seconds)", 1, 10, 2)
    patrol_date = controls[1].date_input("Simulated patrol date", value=date.today())
    patrol_clock = controls[2].time_input(
        "Simulated start time",
        value=time(0, 0),
        help="Defaults to midnight so overnight alert rules can be demonstrated.",
    )
    vehicle_stop_threshold = st.slider(
        "Vehicle-near-gate alert threshold (seconds)",
        min_value=30,
        max_value=600,
        value=120,
        step=30,
        help="Alert only when Gemini reports a stationary vehicle event near a gate "
        "lasting at least this long.",
    )
    if st.session_state.active_frames:
        st.session_state.active_alerts = evaluate_alerts(
            st.session_state.active_frames,
            events=st.session_state.active_events,
            vehicle_stop_threshold_seconds=float(vehicle_stop_threshold),
        )
    api_key = get_api_key()

    if not api_key:
        st.warning(
            "Add `GEMINI_API_KEY` in Streamlit app settings → Secrets before "
            "processing video. No observations are shown until a video is analyzed."
        )
    if st.button(
        "Process Video",
        type="primary",
        disabled=not api_key or (selected_file is None and video_upload is None),
    ):
        if selected_file is None and video_upload is None:
            st.error("Choose a bundled sample or select an MP4 upload.")
            return
        try:
            if selected_file is not None:
                video_name = selected_file.name
                video_bytes = selected_file.read_bytes()
            elif video_upload is not None:
                video_name = video_upload.name
                video_bytes = video_upload.getvalue()
            else:
                st.error("Choose a bundled sample or select an MP4 upload.")
                return
            video_hash = hashlib.sha256(video_bytes).hexdigest()
            start_time = datetime.combine(patrol_date, patrol_clock)
            analysis_cache = st.session_state.video_analysis_cache
            if video_hash in analysis_cache:
                cached_analysis = analysis_cache[video_hash]
                visual_frames = cached_analysis["frames"]
                video_events = cached_analysis["events"]
            else:
                with st.status(
                    "Preparing timestamped frame index...", expanded=True
                ) as status:
                    samples = extract_video_frames(
                        video_bytes,
                        video_name,
                        sample_every_seconds=float(interval),
                    )
                    analysis = analyze_video(
                        video_bytes,
                        video_name,
                        samples,
                        api_key,
                        model_name=get_model_name(),
                        progress_callback=lambda message: status.update(
                            label=message, state="running"
                        ),
                    )
                    visual_frames = create_indexed_frames(
                        samples, analysis["frame_observations"]
                    )
                    video_events = analysis["events"]
                    analysis_cache[video_hash] = {
                        "frames": visual_frames,
                        "events": video_events,
                    }
                    while len(analysis_cache) > 3:
                        analysis_cache.pop(next(iter(analysis_cache)))
                    status.update(
                        label="Native video analysis complete",
                        state="complete",
                        expanded=False,
                    )
            frames = simulate_telemetry(visual_frames, start_time)
            frames = associate_events_to_frames(video_events, frames)
            events = correlate_events_with_telemetry(video_events, frames)
            alerts = evaluate_alerts(
                frames,
                events=events,
                vehicle_stop_threshold_seconds=float(vehicle_stop_threshold),
            )
            get_index().replace_frames(frames)
            get_index().replace_events(events)
            st.session_state.active_frames = frames
            st.session_state.active_events = events
            st.session_state.active_alerts = alerts
            st.session_state.active_source = (
                "Bundled video" if selected_file is not None else "Uploaded MP4"
            )
            st.session_state.active_title = video_name
            st.session_state.pop("video_summary", None)
            st.success(
                f"Analyzed {len(events)} temporal events and indexed {len(frames)} "
                f"representative frames from {video_name}. Telemetry is simulated."
            )
        except (ValueError, TimeoutError, APIError) as exc:
            st.error(f"Video processing failed: {exc}")

    if st.session_state.active_source == "Uploaded MP4":
        render_video_results(api_key)
    elif st.session_state.active_source == "Bundled video":
        render_video_results(api_key)
    if not st.session_state.active_frames:
        st.info(
            "Choose a bundled sample or upload an MP4, set the simulated patrol "
            "start time, then select **Process Video**."
        )


def render_video_results(api_key: str) -> None:
    frames = st.session_state.active_frames
    events = st.session_state.active_events
    if not frames:
        return
    st.markdown("### Temporal event timeline")
    render_event_timeline(events, frames)
    st.markdown("### Representative indexed frames")
    st.caption(
        "These local thumbnails are for frame indexing and inspection. Gemini's "
        "primary analysis used the complete uploaded video."
    )
    if api_key and st.button("Generate one-sentence video summary"):
        try:
            with st.spinner("Summarizing indexed observations…"):
                st.session_state.video_summary = summarize_observations(
                    frames, api_key, events=events, model_name=get_model_name()
                )
        except (ValueError, APIError) as exc:
            st.error(f"Summary request failed: {exc}")
    if st.session_state.get("video_summary"):
        st.info(st.session_state.video_summary, icon=":material/auto_awesome:")
    show_frame_cards(frames[:6])


def render_event_timeline(
    events: list[dict[str, Any]], frames: list[dict[str, Any]]
) -> None:
    if not events:
        st.info("No temporal events were identified in this video.")
        return
    frames_by_id = {frame["frame_id"]: frame for frame in frames}
    for event in sorted(
        events, key=lambda item: item["first_observed_offset_seconds"]
    ):
        event_title = (
            f"{event['first_observed_timestamp']}–{event['last_observed_timestamp']} "
            f"· {event['object_category']} · "
            f"{event['estimated_duration_seconds']:g}s"
        )
        with st.expander(event_title):
            st.write(event["description"])
            st.caption(
                f"{event['event_type'].replace('_', ' ').title()} · "
                f"Visual zone: {event.get('location_zone') or 'not identifiable'} · "
                f"Confidence: {event['confidence']:.0%}"
            )
            if event.get("observations"):
                st.markdown("**Supporting observations**")
                for observation in event["observations"]:
                    st.write(f"- {observation}")
            if event.get("supporting_timestamps"):
                st.caption(
                    "Supporting video timestamps: "
                    + ", ".join(event["supporting_timestamps"])
                )
            st.caption(event["telemetry_note"])
            telemetry = event.get("simulated_telemetry", [])
            if telemetry:
                point = telemetry[0]
                st.caption(
                    f"Correlated simulated patrol context: "
                    f"{point['simulated_sector']} · {point['simulated_altitude_m']} m "
                    f"at {point['patrol_timestamp']}"
                )
            supporting_frames = [
                frames_by_id[frame_id]
                for frame_id in event.get("associated_frame_ids", [])
                if frame_id in frames_by_id
            ]
            if supporting_frames:
                st.markdown("**Associated indexed frames**")
                show_frame_cards(supporting_frames)


def show_frame_cards(frames: list[dict[str, Any]]) -> None:
    for start in range(0, len(frames), 3):
        columns = st.columns(3)
        for column, frame in zip(columns, frames[start : start + 3]):
            with column:
                render_frame_image(frame)
                st.markdown(
                    f"**{frame.get('visual_location', 'Unknown visual zone')}** · "
                    f"`{frame.get('video_timestamp', frame['timestamp'][11:19])}`"
                )
                st.caption(f"Simulated sector: {frame['location']}")
                st.caption(frame["description"])
                labels = frame.get("objects", [])
                st.caption(" · ".join(labels) if labels else "No objects confidently identified")


def render_overview() -> None:
    frames = st.session_state.active_frames
    alerts = st.session_state.active_alerts
    observations = pd.DataFrame(
        [
            {
                "Video offset": frame["video_timestamp"],
                "Simulated patrol time": datetime.fromisoformat(frame["timestamp"]),
                "Simulated sector": frame["location"],
                "Visual zone": frame.get("visual_location", "Not identified"),
                "Activity": frame["activity"].replace("_", " ").title(),
                "Objects": ", ".join(frame["objects"]) if frame["objects"] else "—",
                "Altitude": f"{frame['altitude_m']} m" if frame.get("altitude_m") is not None else "Unknown",
                "Confidence": f"{frame['confidence']:.0%}" if frame.get("confidence") is not None else "—",
            }
            for frame in frames
        ]
    )
    if not observations.empty:
        observations["Simulated patrol time"] = observations[
            "Simulated patrol time"
        ].dt.strftime("%H:%M:%S")

    metric_columns = st.columns(5)
    metric_columns[0].metric("Frames indexed", len(frames))
    metric_columns[1].metric("Temporal events", len(st.session_state.active_events))
    metric_columns[2].metric(
        "Overnight activity alerts",
        sum(a["category"] == "Overnight activity" for a in alerts),
    )
    metric_columns[3].metric(
        "Extended vehicle stops",
        sum(a["category"] == "Extended vehicle stop" for a in alerts),
    )
    metric_columns[4].metric(
        "Simulated safety alerts",
        sum(a["category"] == "Simulated flight safety" for a in alerts),
    )

    st.caption(
        "Video offsets and event descriptions are visual-model observations. "
        "Patrol timestamps, local position, sector, and altitude are simulated, "
        "not embedded drone telemetry."
    )
    left, right = st.columns([1.25, 0.75], gap="large")
    with left:
        st.subheader("Patrol activity")
        st.dataframe(observations, width="stretch", hide_index=True)
    with right:
        st.subheader("Priority alerts")
        if not alerts:
            st.success("No rule-based alerts for this patrol.")
        for alert in alerts:
            st.markdown(
                f"<div class='alert-card'><b>⚠ {escape(str(alert['severity']))} · "
                f"{escape(str(alert['category']))}</b>"
                f"<br>{escape(str(alert['message']))}<br><span class='muted'>"
                f"{escape(str(alert['rule']))}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
    st.subheader("Video event timeline")
    render_event_timeline(st.session_state.active_events, frames)
    st.subheader("Representative frames")
    show_frame_cards(frames[:3])


def render_index() -> None:
    st.subheader("Search indexed frames and events")
    st.caption("Frames and temporal events are stored in the session's SQLite index.")
    query_col, object_col = st.columns(2)
    query = query_col.text_input("Search description, location, or activity", placeholder="e.g. main gate")
    object_name = object_col.text_input("Filter by object", placeholder="e.g. truck or person")
    indexed_timestamps = [
        datetime.fromisoformat(frame["timestamp"])
        for frame in get_index().search()
    ]
    min_date = min((value.date() for value in indexed_timestamps), default=date.today())
    max_date = max((value.date() for value in indexed_timestamps), default=min_date)
    date_col1, date_col2 = st.columns(2)
    start_date = date_col1.date_input("From date", value=min_date)
    end_date = date_col2.date_input("To date", value=max_date)
    time_col1, time_col2 = st.columns(2)
    start_clock = time_col1.time_input("From time", value=time.min)
    end_clock = time_col2.time_input("To time", value=time.max)
    start_datetime = datetime.combine(start_date, start_clock)
    end_datetime = datetime.combine(end_date, end_clock)
    if start_datetime > end_datetime:
        st.error("Start of the search range must be on or before its end.")
        return
    end_exclusive = (end_datetime + timedelta(microseconds=1)).isoformat()
    results = get_index().search(
        query=query,
        object_name=object_name,
        start_time=start_datetime.isoformat(),
        end_time=end_exclusive,
    )
    event_results = get_index().search_events(
        query=query,
        object_name=object_name,
        start_time=start_datetime.isoformat(),
        end_time=end_exclusive,
    )
    st.caption(f"{len(results)} matching frame{'s' if len(results) != 1 else ''}")
    st.caption(
        f"{len(event_results)} matching temporal event"
        f"{'s' if len(event_results) != 1 else ''}"
    )
    if results:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Video timestamp": frame.get("video_timestamp", ""),
                        "Patrol timestamp (simulated)": format_time(frame["timestamp"]),
                        "Visual zone": frame.get("visual_location", "Not identified"),
                        "Objects": ", ".join(frame["objects"]) if frame["objects"] else "—",
                        "Activity": frame["activity"],
                        "Description": frame["description"],
                        "Simulated altitude": f"{frame['altitude_m']} m" if frame["altitude_m"] is not None else "Unknown",
                        "Associated events": ", ".join(frame.get("event_ids", [])) or "—",
                    }
                    for frame in results
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        with st.expander("Frame thumbnails"):
            show_frame_cards(results[:9])
    if event_results:
        st.markdown("**Matching events**")
        indexed_frames = get_index().search()
        render_event_timeline(event_results, indexed_frames)
    if not results and not event_results:
        st.info("No indexed frames or events match those filters.")


def render_analyst() -> None:
    st.subheader("Ask the analyst")
    st.caption(
        "Responses use indexed visual observations and temporal events; "
        "simulated telemetry is explicitly labeled."
    )
    question = st.text_input(
        "Question",
        placeholder="What objects were observed? Did the blue truck enter more than once?",
    )
    api_key = get_api_key()
    if st.button(
        "Ask",
        type="primary",
        disabled=not question.strip() or not st.session_state.active_frames,
    ):
        if api_key:
            try:
                with st.spinner("Reviewing patrol context…"):
                    answer = answer_with_context(
                        question,
                        st.session_state.active_frames,
                        api_key,
                        events=st.session_state.active_events,
                        model_name=get_model_name(),
                    )
                st.session_state.last_answer = answer
            except (ValueError, APIError) as exc:
                st.error(f"Analyst request failed: {exc}")
        else:
            st.session_state.last_answer = deterministic_answer(
                question, st.session_state.active_frames
            )
    if st.session_state.get("last_answer"):
        st.info(st.session_state.last_answer)
    if not api_key:
        st.caption(
            "Without a Gemini key, basic object-count answers work only after "
            "observations have been processed."
        )


initialize_session()
sidebar_controls()

st.markdown(
    f"""
    <div class="hero">
      <div class="hero-kicker">Property monitoring · {st.session_state.active_source}</div>
      <h1>Aerial Watch</h1>
      <p>Temporal video events, searchable frame evidence, and clearly labeled telemetry.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

video_source_panel()

tab_overview, tab_index, tab_analyst = st.tabs(
    ["Operations overview", "Frame index", "Ask the analyst"]
)
with tab_overview:
    render_overview()
with tab_index:
    render_index()
with tab_analyst:
    render_analyst()

st.divider()
st.caption(
    "Prototype only · Alerts are rule-based demonstrations, not emergency response. "
    "Native video models can miss brief events, estimate timestamps imperfectly, "
    "and do not guarantee object identity tracking."
)
