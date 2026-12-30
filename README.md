# Drone Security Analyst

A prototype dashboard for exploring simulated drone video, telemetry, indexed
observations, and security alerts.

## Setup

1. Use Python 3.12 to create and activate a project virtual environment:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies with `python -m pip install -r requirements.txt`.
3. Optionally copy `.streamlit/secrets.toml.example` to
   `.streamlit/secrets.toml` and set `GEMINI_API_KEY`.
4. Start the dashboard with `streamlit run app.py`.

The Gemini key is optional for the starter dashboard. Keep real credentials out
of source control; use Streamlit secrets for local development and deployment.

## Project layout

- `app.py`: Streamlit entry point.
- `src/drone_security/`: simulation, frame indexing, vision analysis, and alert
  logic.
- `tests/`: automated tests.
