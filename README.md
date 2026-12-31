# Drone Security Analyst Agent

A local video-review interface for grouped DCSASS recordings and native Gemini
video analysis.

## Run locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Video analysis requires `GEMINI_API_KEY` in
`.streamlit/secrets.toml`.
The default model is `gemini-helium` for native video analysis; set
`GEMINI_MODEL = "gemini-3.5-flash-lite"` to use the faster fallback.

## Video sources

Choose a standalone video with **From Finder / File Explorer** to open the
browser's system file picker. This works for local Streamlit and deployed
Streamlit Community Cloud. Use **Browse video collections** to select one of
the bundled sample videos.

The collection browser lists only the standalone videos placed in
`sample_videos/`; it does not show the full DCSASS or anomaly datasets:

```text
sample_videos/
```

Put standalone videos directly in `sample_videos/` to include them
in the repository and deploy them with Streamlit Community Cloud. Keep each
file within GitHub's 100 MB per-file limit. The larger datasets under
`Drone videos/` remain local and ignored by Git. If the hosting runtime cannot
transcode a browser preview, the app retains the original video for analysis
and warns that playback may be unavailable.
The root `packages.txt` installs FFmpeg on Streamlit Community Cloud; it is used
to create browser-compatible H.264 previews when OpenCV cannot encode H.264.

Standalone uploads and bundled sample videos use only the first 60 seconds for
preview and analysis. The full DCSASS and anomaly datasets remain in the
repository's local data folder and are not selectable from the browser.

## Analysis

Gemini receives the combined video through a streaming Interactions API request
and returns temporally supported events. As complete event objects arrive, the
activity panel shows them as provisional; the final validated response replaces
that live view after the stream completes. Streamlit updates its browser over
its existing connection; the app does not expose a separate SSE endpoint.
In parallel, OpenCV samples a frame every ten seconds for the searchable frame
index, and Gemini describes those images in batches of four, with up to three
requests running concurrently. Running both analyses together can increase
Gemini API concurrency. This interval-based index is not an index of every
decoded video frame. Event records are associated with nearby samples; event
detection does not determine which frames are indexed.
Simulated telemetry represents a docked, fixed camera with constant position
and altitude, and timestamps aligned to video offsets. It is illustrative, not
measured camera or drone data.
Gemini is prompted to look for all DCSASS incident categories: abuse, arrest,
arson, assault, burglary, explosion, fighting, road accidents, robbery,
shooting, shoplifting, stealing, and vandalism. It classifies each event as
normal or alert; legal intent or an incident label is not inferred when its
defining action is not visible.
The Activity column uses a concise free-text label for the observed action;
normal/alert remains a separate classification.

Results are shown in a time-ordered table with start/end time, type, object,
activity, and duration. Visual event logs are green and Gemini-classified
visual alerts are red. Select a row to seek the player to that event's start,
and read Gemini's one-sentence whole-video summary below the player. Simulated
telemetry is retained for demonstration, but it does not determine alert
classification.
The searchable frame index lists each sample's timestamp, objects, and concise
description; use its View action to inspect a thumbnail. Analyst questions use
the current timestamped frame/event index. Follow-up answers are grounded in
the index and should not infer details for unsampled moments. Events with
timestamps outside the decoded clip duration are silently skipped; valid
events are retained.
