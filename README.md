# Drone Security Analyst

Streamlit prototype for native Gemini video understanding, timestamped frame and
event indexing, simulated telemetry correlation, and explainable alerts.

## Feature spec

**Value:** Help a property operator review a patrol using clip-level temporal
events and timestamped visual observations, while clearly separating simulated
flight telemetry from evidence visible in the video.

**Key requirements**

1. Select one of the bundled MP4 samples or upload another MP4, then explicitly
   start analysis with **Process Video**.
2. Record timestamped frame observations and temporal events with searchable
   descriptions, objects, supporting timestamps, and event-to-frame links.
3. Correlate visual events with explicitly simulated telemetry, show explainable
   overnight and configurable extended-stop alerts, and support grounded Q&A.

## Architecture

```text
Bundled or uploaded MP4
        │
        ├─> OpenCV representative thumbnails ───────────────────┐
        │                                                        │
        └─> Gemini Files API ─> wait for ACTIVE ─> native video  │
                                           analysis              │
                                         ├─> temporal events     │
                                         └─> timestamped visual observations
                                                    │            │
                                  event/frame association ───────┘
                                                    │
                                  simulated telemetry by offset
                                                    │
                                  event alerts + SQLite indexes
                                                    │
                                  Streamlit dashboard/search/Q&A
```

Gemini receives the complete MP4 once per distinct video in the current Streamlit
session. The app waits for the Files API processing state to become `ACTIVE`,
requests JSON temporal events and observations, and deletes the remote Gemini
file and completed background interaction after inference. Background interactions
require temporary server-side storage while they run; if the app stops before
cleanup, Google retains them for up to 1 day on the free tier or 55 days on the
paid tier. Uploaded Files API media is retained for up to 48 hours if cleanup is
interrupted. OpenCV still samples up to 12 representative images locally for
thumbnails and frame-level indexing; those images are not the primary AI input.
The three most recently analyzed videos are cached in the Streamlit session.

The source clips do not include synchronized drone telemetry. The app generates
explicitly simulated patrol timestamps, local XY positions, sectors, and
altitudes from video offsets. Event-to-telemetry links are marked simulated and
must not be treated as visual evidence or measured drone coordinates.

### Gemini limits and cost

- The default model is the stable `gemini-3.5-flash-lite`, which supports video
  input and agentic/automatic video processing in the current Gemini Developer
  API. Set `GEMINI_MODEL` in Streamlit Secrets or the environment to select
  another model documented as supporting video input.
- The app accepts MP4 uploads up to 200 MB. Gemini's Files API documentation
  currently allows up to 2 GB per file and 20 GB per project; inline video has a
  much lower request-size limit, so this app uses Files API uploads.
- The app deliberately accepts MP4 only. Google's current documentation does not
  publish one universal maximum duration for uploaded Files API video; the
  practical limits are file size, model context (1,048,576 input tokens for this
  model), quota, and processing time. This app times out after 5 minutes waiting
  for file processing and 15 minutes waiting for inference. Its `"auto"` mode
  routes longer supported videos through agentic timeline inspection.
- Files are processed asynchronously before inference. The app polls with a
  bounded wait, and reports timeouts, failed processing, API errors, and invalid
  model responses without silently switching to frame-only analysis.
- Gemini may sample frames internally (video understanding is not guaranteed
  frame-by-frame), estimates timestamps and durations, and can miss brief events.
  Returned observations are not proof of continuous presence or reliable
  cross-frame identity tracking. Event durations are model estimates, not
  measured dwell times.
- See Google's current
  [video-understanding guide](https://aistudio.google.com/docs/video-understanding)
  and [Files API guide](https://aistudio.google.com/docs/files) for format,
  limits, and model support updates. The API also documents an 8-hours/day
  free-tier cap for public YouTube URL input; this app uploads MP4 files instead.
- Current published standard paid-tier pricing for `gemini-3.5-flash-lite` is
  $0.30 per million input tokens (including video) and $2.50 per million output
  tokens; free-tier availability and quotas are limited and may change. Check
  Google's current
  [model pricing](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite#pricing)
  before deployment. Video token consumption depends on clip length and processing.
- Gemini API data handling depends on the selected billing tier and Google
  terms. The background video-analysis interaction is stored only as long as
  needed for polling and is deleted after completion; separate summary and Q&A
  interactions use stateless requests. Storage settings do not override the
  provider's data-use terms. Review Google's [API terms](https://ai.google.dev/gemini-api/terms)
  before sending sensitive footage.

Frame and event indexes use session-scoped in-memory SQLite. They support text,
object, and date/time filtering but are not durable across sessions. A
production design would persist media and metadata separately and ingest
synchronized drone telemetry.

## Sample videos

The original files are kept locally in `Drone videos/` and are excluded from
Git. Five compact derivatives are bundled under `assets/sample_videos/` for the
hosted dropdown. They are resized to a maximum 640-pixel dimension and
approximately 10 fps; combined size is about 56 MB. Users can also upload an
MP4 from the app.

## Alert rules

- A person label on one or more indexed frames during the simulated overnight
  window creates an overnight-activity alert. Repeated labels are **not**
  identity tracking and do not establish continuous presence or loitering.
- A vehicle-near-gate event reported as stopped/stationary raises an alert only
  when its model-estimated duration reaches the user-configured threshold
  (default 120 seconds). The rule is visible with each alert; this estimate does
  not establish continuous presence.
- A person label paired with simulated altitude below 8 m creates a simulated
  flight-safety notice. This does not measure physical clearance.

These are prototype rules, not a validated safety or emergency-response system.
Descriptions, labels, and event estimates come from Gemini; simulation is
limited to accompanying telemetry and telemetry-dependent alert evaluation.

## Setup

1. Use Python 3.12:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Set `GEMINI_API_KEY` in `.streamlit/secrets.toml` for local work, or in the
   deployed app's Streamlit Secrets settings. `GEMINI_MODEL` is optional and
   defaults to `gemini-3.5-flash-lite`.
3. Run `streamlit run app.py`.
4. Run checks with `python -m pytest -q`.

The Gemini key is required to process videos, create the AI summary, and answer
contextual questions. The app defaults to `gemini-3.5-flash-lite` using the
Gemini Interactions and Files APIs. Set `GEMINI_MODEL` in `.streamlit/secrets.toml`
or the deployment environment only to a model documented as supporting video
input and processing mode `auto`. The Python SDK requirement includes support
for automatic video processing. Never commit API keys.
