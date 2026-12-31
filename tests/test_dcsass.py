import cv2
import numpy as np
import pytest

from src.drone_security import dcsass
from src.drone_security.vision import get_video_duration


def create_segment(path, value, *, fps=10, frame_count=20):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (64, 48),
    )
    assert writer.isOpened()
    for _ in range(frame_count):
        writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    writer.release()


def test_catalog_groups_recording_segments_and_sorts_numeric_suffixes(tmp_path):
    group = tmp_path / "Abuse" / "Abuse001_x264.mp4"
    group.mkdir(parents=True)
    for index in (10, 2, 0, 1, 3, 4, 5, 6, 7, 8, 9):
        (group / f"Abuse001_x264_{index}.mp4").touch()
    ignored_group = tmp_path / "Labels" / "Labels001_x264.mp4"
    ignored_group.mkdir(parents=True)
    (ignored_group / "Labels001_x264_0.mp4").touch()

    videos = dcsass.list_dcsass_videos(tmp_path)

    assert len(videos) == 1
    assert videos[0].source_id == "Abuse/Abuse001_x264.mp4"
    assert videos[0].label == "Abuse · Abuse001_x264.mp4"
    assert [part.name for part in videos[0].parts] == [
        f"Abuse001_x264_{index}.mp4" for index in range(11)
    ]


def test_catalog_rejects_missing_segment_numbers(tmp_path):
    group = tmp_path / "Abuse" / "Abuse001_x264.mp4"
    group.mkdir(parents=True)
    (group / "Abuse001_x264_0.mp4").touch()
    (group / "Abuse001_x264_2.mp4").touch()

    with pytest.raises(ValueError, match="numbered continuously"):
        dcsass.list_dcsass_videos(tmp_path)


def test_combined_video_preserves_segment_order_and_total_duration(tmp_path):
    group = tmp_path / "Arrest" / "Arrest001_x264.mp4"
    group.mkdir(parents=True)
    create_segment(group / "Arrest001_x264_1.mp4", 180)
    create_segment(group / "Arrest001_x264_0.mp4", 30)
    source = dcsass.list_dcsass_videos(tmp_path)[0]

    combined_bytes = dcsass.combine_dcsass_video(source)
    combined_path = tmp_path / "combined.mp4"
    combined_path.write_bytes(combined_bytes)
    capture = cv2.VideoCapture(str(combined_path))

    assert capture.isOpened()
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 40
    assert get_video_duration(combined_bytes, combined_path.name) == 4
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    first_ok, first_frame = capture.read()
    capture.set(cv2.CAP_PROP_POS_FRAMES, 20)
    second_ok, second_frame = capture.read()
    capture.release()

    assert first_ok and second_ok
    assert float(first_frame.mean()) < 50
    assert float(second_frame.mean()) > 150


def test_combined_video_stops_at_duration_limit_across_segments(tmp_path):
    group = tmp_path / "Arrest" / "Arrest002_x264.mp4"
    group.mkdir(parents=True)
    create_segment(group / "Arrest002_x264_0.mp4", 30)
    create_segment(group / "Arrest002_x264_1.mp4", 180)
    source = dcsass.list_dcsass_videos(tmp_path)[0]

    combined_bytes = dcsass.combine_dcsass_video(
        source,
        max_duration_seconds=3,
    )
    combined_path = tmp_path / "limited.mp4"
    combined_path.write_bytes(combined_bytes)
    capture = cv2.VideoCapture(str(combined_path))

    assert capture.isOpened()
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 30
    assert get_video_duration(combined_bytes, combined_path.name) == 3
    capture.release()
