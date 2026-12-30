# Drone Security Analyst

Streamlit prototype for processing selected drone clips, indexing sampled-frame
observations, generating simulated telemetry, and surfacing transparent alerts.

## Feature spec

**Value:** Help a property operator review a patrol quickly by describing
sampled video frames, attaching a timestamped telemetry track, and making
observations searchable.

**Key requirements**

1. Select one of the bundled MP4 samples or upload another MP4, then explicitly
   start analysis with **Process Video**.
2. Record frame descriptions and object labels with timestamps, simulated
   position/altitude, and searchable context.
3. Show overnight person detections and telemetry-rule alerts; support follow-up
   questions grounded in the indexed observations.

## Architecture

```text
Bundled MP4 ─┐
             ├─> OpenCV samples stills ─> Gemini vision ─> frame observations
Uploaded MP4 ┘                                             │
                                                          ├─> simulated telemetry
                                                          ├─> alert rules
                                                          └─> SQLite frame index
                                                                  │
                                                       Streamlit dashboard/search/Q&A
```

Video is sampled into at most 12 still frames and sent to Gemini together for
description/object labels. Sampling is spread across the clip; the target
interval can widen for longer clips, and events between samples may be missed.
The source clips do not include synchronized drone telemetry. The app therefore
generates explicitly labeled simulation timestamps, local XY positions, sectors,
and altitudes based on each frame's clip offset. They are not real GPS or
measurements.

The frame index uses session-scoped in-memory SQLite. It supports text, object,
and date/time filtering but is not durable across sessions. A production design
would persist original media and metadata separately, ingest synchronized drone
telemetry, and scale frame analysis and alerting with independent workers.

## Sample videos

The original files are kept locally in `Drone videos/` and are excluded from
Git. Five compact derivatives are bundled under `assets/sample_videos/` for the
hosted dropdown. They are resized to a maximum 640-pixel dimension and
approximately 10 fps; combined size is about 56 MB. Users can also upload an
MP4 from the app.

## Alert rules

- A person label on one or more sampled frames during the simulated overnight
  window creates an overnight-activity alert. Repeated labels are **not**
  identity tracking and do not establish continuous presence or loitering.
- A person label paired with simulated altitude below 8 m creates a simulated
  flight-safety notice. This does not measure physical clearance.

These are prototype rules, not a validated safety or emergency-response system.
Descriptions and labels for real uploaded/bundled clips come from Gemini; the
simulation is limited to the accompanying telemetry and alert evaluation.

## Setup

1. Use Python 3.12:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Set `GEMINI_API_KEY` in `.streamlit/secrets.toml` for local work, or in the
   deployed app's Streamlit Secrets settings.
3. Run `streamlit run app.py`.
4. Run checks with `python -m pytest -q`.

The Gemini key is required to process videos, create the AI summary, and answer
contextual questions. Never commit the key.
