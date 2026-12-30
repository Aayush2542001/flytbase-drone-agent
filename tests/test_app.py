from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_lists_bundled_samples_and_starts_without_fake_observations():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run()

    assert not app.exception
    assert len(app.selectbox) == 1
    assert len(app.selectbox[0].options) == 6
    assert "13384217_3840_2160_50fps-demo" in app.selectbox[0].options
    assert [metric.value for metric in app.metric[:2]] == ["0", "0"]

    app.selectbox[0].set_value("Upload an MP4").run()

    assert len(app.file_uploader) == 1
    process_button = next(button for button in app.button if button.label == "Process Video")
    assert process_button.disabled
