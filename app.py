import streamlit as st


st.set_page_config(
    page_title="Drone Security Analyst",
    page_icon=":material/security:",
    layout="wide",
)

st.title("Drone Security Analyst")
st.caption("Property monitoring prototype · simulated video and telemetry")

st.info(
    "Project scaffold is ready. The next step is to add the simulated flight, "
    "frame analysis, searchable event index, and alert rules."
)

try:
    gemini_configured = bool(st.secrets.get("GEMINI_API_KEY", ""))
except FileNotFoundError:
    gemini_configured = False

if gemini_configured:
    st.success("Gemini API key detected.")
else:
    st.warning(
        "Gemini API key is not configured. Add it to "
        "`.streamlit/secrets.toml` when you are ready to enable Gemini."
    )
