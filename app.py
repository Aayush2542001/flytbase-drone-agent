from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from google.genai.errors import APIError

from src.drone_security.alerts import evaluate_alerts
from src.drone_security.index import FrameIndex
from src.drone_security.simulator import simulate_telemetry
from src.drone_security.vision import (
    analyze_sampled_frames,
    answer_with_context,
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
    [data-testid="stAppViewContainer"] { background: #0b1118; }
    [data-testid="stSidebar"] { background: #101923; }
    .hero {
        padding: 1.4rem 1.7rem; border-radius: 18px; margin-bottom: 1.2rem;
        background: linear-gradient(115deg, #142a38 0%, #163b43 58%, #174c49 100%);
        border: 1px solid #28565a;
    }
    .hero-kicker { color: #7de1c1; text-transform: uppercase; letter-spacing: .14em;
        font-size: .73rem; font-weight: 700; }
    .hero h1 { margin: .25rem 0 .35rem; font-size: 2rem; }
    .hero p { color: #b6c8d2; margin: 0; }
    .hero h1, .hero p { color: #e7edf3; }
    [data-testid="stAppViewContainer"] { color: #e7edf3; }
    [data-testid="stSidebar"] { color: #e7edf3; }
    .alert-card {
        padding: 1rem 1.1rem; border: 1px solid #6d4a39; border-left: 4px solid #ff9a67;
        background: #241e1b; border-radius: 12px; margin: .5rem 0;
        color: #f3e7dd;
    }
    .soft-card { padding: .8rem 1rem; border: 1px solid #273744; border-radius: 12px;
        background: #111c26; margin: .35rem 0; color: #e7edf3; }
    .muted { color: #91a2ae; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_api_key() -> str:
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except (FileNotFoundError, KeyError):
        return ""


def get_index() -> FrameIndex:
    if "frame_index" not in st.session_state:
        st.session_state.frame_index = FrameIndex()
    return st.session_state.frame_index


def initialize_session() -> None:
    if "active_frames" not in st.session_state:
        st.session_state.active_frames = []
        st.session_state.active_alerts = []
        st.session_state.active_source = "No video processed"
        st.session_state.active_title = "Choose a video to begin"
        get_index().replace_frames([])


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
        st.caption(f"{get_index().count()} frames indexed in this session")
        api_key = get_api_key()
        if api_key:
            st.success("Gemini connected", icon=":material/auto_awesome:")
        else:
            st.caption("Gemini key not detected — video processing is unavailable.")
        if st.button("Clear processed patrol", width="stretch"):
            st.session_state.active_frames = []
            st.session_state.active_alerts = []
            st.session_state.active_source = "No video processed"
            st.session_state.active_title = "Choose a video to begin"
            st.session_state.pop("video_summary", None)
            st.session_state.pop("last_answer", None)
            get_index().replace_frames([])
            st.rerun()


def video_source_panel() -> None:
    st.subheader("Process a patrol video")
    st.write(
        "Choose a bundled sample or upload an MP4. Processing samples frames, "
        "asks Gemini to describe them, and attaches explicitly simulated telemetry."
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
        "Up to 12 still frames are sampled across the clip; the target interval "
        "may widen for longer videos. Events between sampled frames can be missed."
    )

    controls = st.columns(3)
    interval = controls[0].slider("Target sample interval (seconds)", 1, 10, 2)
    patrol_date = controls[1].date_input("Simulated patrol date", value=date.today())
    patrol_clock = controls[2].time_input(
        "Simulated start time",
        value=time(0, 0),
        help="Defaults to midnight so overnight alert rules can be demonstrated.",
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
            with st.spinner("Sampling video and analyzing frames with Gemini…"):
                samples = extract_video_frames(
                    video_bytes,
                    video_name,
                    sample_every_seconds=float(interval),
                )
                observations = analyze_sampled_frames(samples, api_key)
                frames = simulate_telemetry(
                    observations,
                    datetime.combine(patrol_date, patrol_clock),
                )
                alerts = evaluate_alerts(frames)
                get_index().replace_frames(frames)
                st.session_state.active_frames = frames
                st.session_state.active_alerts = alerts
                st.session_state.active_source = (
                    "Bundled video" if selected_file is not None else "Uploaded MP4"
                )
                st.session_state.active_title = video_name
                st.session_state.pop("video_summary", None)
            st.success(
                f"Processed {len(frames)} sampled frames from {video_name}. "
                "Synthetic telemetry is attached to each observation."
            )
        except (ValueError, json.JSONDecodeError, APIError) as exc:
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
    if not frames:
        return
    st.markdown("### Sampled video frames")
    st.caption(
        "A video upload is reduced to still images at the selected interval. "
        "Events between sampled frames can be missed."
    )
    if api_key and st.button("Generate one-sentence video summary"):
        try:
            with st.spinner("Summarizing indexed observations…"):
                st.session_state.video_summary = summarize_observations(frames, api_key)
        except (ValueError, APIError) as exc:
            st.error(f"Summary request failed: {exc}")
    if st.session_state.get("video_summary"):
        st.info(st.session_state.video_summary, icon=":material/auto_awesome:")
    show_frame_cards(frames[:6])


def show_frame_cards(frames: list[dict[str, Any]]) -> None:
    for start in range(0, len(frames), 3):
        columns = st.columns(3)
        for column, frame in zip(columns, frames[start : start + 3]):
            with column:
                render_frame_image(frame)
                st.markdown(f"**{frame['location']}** · `{frame['timestamp'][11:19]}`")
                st.caption(frame["description"])
                labels = frame.get("objects", [])
                st.caption(" · ".join(labels) if labels else "No objects confidently identified")


def render_overview() -> None:
    frames = st.session_state.active_frames
    alerts = st.session_state.active_alerts
    observations = pd.DataFrame(
        [
            {
                "Time": datetime.fromisoformat(frame["timestamp"]),
                "Location": frame["location"],
                "Activity": frame["activity"].replace("_", " ").title(),
                "Objects": ", ".join(frame["objects"]) if frame["objects"] else "—",
                "Altitude": f"{frame['altitude_m']} m" if frame.get("altitude_m") is not None else "Unknown",
                "Confidence": f"{frame['confidence']:.0%}" if frame.get("confidence") is not None else "—",
            }
            for frame in frames
        ]
    )
    if not observations.empty:
        observations["Time"] = observations["Time"].dt.strftime("%H:%M:%S")

    metric_columns = st.columns(4)
    metric_columns[0].metric("Frames indexed", len(frames))
    metric_columns[1].metric(
        "Objects observed",
        len({obj.lower() for frame in frames for obj in frame.get("objects", [])}),
    )
    metric_columns[2].metric(
        "Overnight activity alerts",
        sum(a["category"] == "Overnight activity" for a in alerts),
    )
    metric_columns[3].metric(
        "Simulated safety alerts",
        sum(a["category"] == "Simulated flight safety" for a in alerts),
    )

    st.caption(
        "Timestamps, local position, sector, and altitude are simulated; "
        "they are not embedded drone telemetry."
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
                f"<div class='alert-card'><b>⚠ {alert['severity']} · {alert['category']}</b>"
                f"<br>{alert['message']}<br><span class='muted'>{alert['rule']}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
    st.subheader("Representative frames")
    show_frame_cards(frames[:3])


def render_index() -> None:
    st.subheader("Search indexed frames")
    st.caption("Every observation is stored as a row in the session's SQLite frame index.")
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
    if start_date > end_date:
        st.error("Start date must be on or before end date.")
        return
    results = get_index().search(
        query=query,
        object_name=object_name,
        start_time=datetime.combine(start_date, time.min).isoformat(),
        end_time=datetime.combine(end_date + timedelta(days=1), time.min).isoformat(),
    )
    st.caption(f"{len(results)} matching frame{'s' if len(results) != 1 else ''}")
    if not results:
        st.info("No indexed frames match those filters.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Timestamp": format_time(frame["timestamp"]),
                    "Simulated location": frame["location"],
                    "Objects": ", ".join(frame["objects"]) if frame["objects"] else "—",
                    "Activity": frame["activity"],
                    "Description": frame["description"],
                    "Altitude": f"{frame['altitude_m']} m" if frame["altitude_m"] is not None else "Unknown",
                    "Position (simulated)": (
                        f"E {frame['position_x_m']} m / N {frame['position_y_m']} m"
                        if frame.get("position_x_m") is not None
                        else "Unknown"
                    ),
                    "Telemetry source": frame["telemetry_source"],
                }
                for frame in results
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    with st.expander("Frame thumbnails"):
        show_frame_cards(results[:9])


def render_analyst() -> None:
    st.subheader("Ask the analyst")
    st.caption("Responses use only the currently indexed frame observations.")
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
                        question, st.session_state.active_frames, api_key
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
      <p>Frame-level context, telemetry, and explainable security alerts in one patrol view.</p>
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
    "Video analysis describes sampled frames and may miss activity between samples."
)
