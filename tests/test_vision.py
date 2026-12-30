import json
from types import SimpleNamespace

import pytest

from src.drone_security import vision


def test_gemini_frame_results_are_normalized_without_live_api_call(monkeypatch):
    class FakeModels:
        def generate_content(self, **kwargs):
            assert kwargs["model"] == vision.MODEL_NAME
            return SimpleNamespace(
                text=json.dumps(
                    [
                        {
                            "description": "A person walks beside a vehicle.",
                            "objects": ["person", "vehicle"],
                            "activity": "walking",
                            "confidence": 0.87,
                        }
                    ]
                )
            )

    monkeypatch.setattr(
        vision.genai,
        "Client",
        lambda api_key: SimpleNamespace(models=FakeModels()),
    )
    sampled = [{"offset_seconds": 4.5, "image_bytes": b"sample-frame"}]

    observations = vision.analyze_sampled_frames(sampled, "test-key")

    assert len(observations) == 1
    assert observations[0]["frame_id"] == "UPLOAD-001"
    assert observations[0]["offset_seconds"] == 4.5
    assert observations[0]["objects"] == ["person", "vehicle"]
    assert observations[0]["confidence"] == 0.87
    assert observations[0]["thumbnail"] == b"sample-frame"


def test_gemini_frame_results_reject_invalid_json(monkeypatch):
    class FakeModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text="not-json")

    monkeypatch.setattr(
        vision.genai,
        "Client",
        lambda api_key: SimpleNamespace(models=FakeModels()),
    )

    with pytest.raises(json.JSONDecodeError):
        vision.analyze_sampled_frames(
            [{"offset_seconds": 0, "image_bytes": b"sample-frame"}],
            "test-key",
        )
