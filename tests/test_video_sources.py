from io import BytesIO
from pathlib import Path

import cv2
from PIL import Image

from src.drone_security.vision import extract_video_frames


SAMPLE_VIDEO_DIR = Path(__file__).resolve().parents[1] / "assets" / "sample_videos"


def test_bundled_sample_videos_are_small_and_sample_the_whole_clip():
    sample_paths = sorted(SAMPLE_VIDEO_DIR.glob("*.mp4"))
    assert len(sample_paths) == 5

    for path in sample_paths:
        assert path.stat().st_size < 100 * 1024 * 1024
        video_bytes = path.read_bytes()
        capture = cv2.VideoCapture(str(path))
        duration_seconds = (
            capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS)
        )
        capture.release()

        sampled = extract_video_frames(
            video_bytes,
            path.name,
            sample_every_seconds=2,
            max_frames=12,
        )

        assert len(sampled) <= 12
        assert sampled[0]["offset_seconds"] == 0
        assert sampled[-1]["offset_seconds"] >= duration_seconds * 0.75
        image = Image.open(BytesIO(sampled[0]["image_bytes"]))
        assert max(image.size) <= 1280
