from src.drone_security.alerts import is_gemini_alert


def test_gemini_alert_classification_is_independent_of_simulated_telemetry():
    assert is_gemini_alert({"classification": "alert", "altitude_m": 30}) is True
    assert is_gemini_alert({"classification": "normal", "altitude_m": 1}) is False


def test_missing_or_unrecognized_classification_is_not_an_alert():
    assert is_gemini_alert({}) is False
    assert is_gemini_alert({"classification": "urgent"}) is False
