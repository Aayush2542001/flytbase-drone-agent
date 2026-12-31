from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from src.drone_security import video_sources
from src.drone_security.vision import extract_video_frames, get_video_duration


def create_long_video(path):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10,
        (64, 48),
    )
    assert writer.isOpened()
    for frame_number in range(300):
        writer.write(np.full((48, 64, 3), frame_number % 255, dtype=np.uint8))
    writer.release()


def test_video_duration_is_probed_without_sampling_frames(tmp_path):
    video_path = tmp_path / "long.mp4"
    create_long_video(video_path)

    assert get_video_duration(video_path.read_bytes(), video_path.name) == 30


def test_only_requested_event_timestamps_are_indexed(tmp_path):
    video_path = tmp_path / "long.mp4"
    create_long_video(video_path)

    extracted = extract_video_frames(
        video_path.read_bytes(),
        video_path.name,
        offsets_seconds=[2, 17, 29],
    )

    assert [frame["offset_seconds"] for frame in extracted] == [2, 17, 29]
    assert len(extracted) == 3
    image = Image.open(BytesIO(extracted[0]["image_bytes"]))
    assert max(image.size) <= 1280


def test_no_event_timestamps_produce_no_frames():
    assert extract_video_frames(b"", "quiet.mp4", offsets_seconds=[]) == []


def create_standalone_video(path, *, fps=10, frame_count=50):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (64, 48),
    )
    assert writer.isOpened()
    for frame_number in range(frame_count):
        writer.write(np.full((48, 64, 3), frame_number, dtype=np.uint8))
    writer.release()


def test_anomaly_catalog_lists_videos_by_category_folder(tmp_path):
    road_accidents = tmp_path / "RoadAccidents"
    robbery = tmp_path / "Robbery"
    road_accidents.mkdir()
    robbery.mkdir()
    (road_accidents / "RoadAccidents001_x264.mp4").touch()
    (robbery / "Robbery001_x264.mp4").touch()
    (tmp_path / "readme.txt").touch()

    videos = video_sources.list_anomaly_videos(tmp_path)

    assert [video.category for video in videos] == ["RoadAccidents", "Robbery"]
    assert videos[0].source_id == "RoadAccidents/RoadAccidents001_x264.mp4"


def test_anomaly_video_is_trimmed_to_maximum_duration(tmp_path):
    source_path = tmp_path / "RoadAccidents001_x264.mp4"
    create_standalone_video(source_path)
    video = video_sources.AnomalyVideo(
        source_id=f"RoadAccidents/{source_path.name}",
        category="RoadAccidents",
        filename=source_path.name,
        path=source_path,
    )

    prepared = video_sources.load_anomaly_video(
        video,
        max_duration_seconds=3,
    )

    assert get_video_duration(prepared, source_path.name) == 3


def test_anomaly_video_shorter_than_limit_is_not_reencoded(tmp_path):
    source_path = tmp_path / "Shooting001_x264.mp4"
    create_standalone_video(source_path, frame_count=20)
    video = video_sources.AnomalyVideo(
        source_id=f"Shooting/{source_path.name}",
        category="Shooting",
        filename=source_path.name,
        path=source_path,
    )
    source_bytes = source_path.read_bytes()

    prepared = video_sources.load_anomaly_video(
        video,
        max_duration_seconds=3,
    )

    assert prepared == source_bytes


def test_sample_video_catalog_lists_all_flat_video_files(tmp_path):
    videos = [tmp_path / f"sample-{index}.mp4" for index in range(8)]
    for path in videos:
        path.touch()
    (tmp_path / "notes.txt").touch()

    catalog = video_sources.list_sample_videos(tmp_path)

    assert [video.filename for video in catalog] == [
        f"sample-{index}.mp4" for index in range(8)
    ]
    assert all(video.category == "Samples" for video in catalog)


def test_uploaded_video_preserves_duration_over_one_minute(tmp_path):
    source_path = tmp_path / "uploaded-source.mp4"
    create_standalone_video(source_path, fps=1, frame_count=65)
    source_bytes = source_path.read_bytes()

    prepared = video_sources.prepare_uploaded_video(
        source_bytes,
        "RoadAccidents032_x264.mp4",
    )

    assert prepared == source_bytes
    assert get_video_duration(prepared, "RoadAccidents032_x264.mp4") == 65
