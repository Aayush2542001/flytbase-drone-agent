from src.drone_security.index import FrameIndex


def example_frames():
    return [
        {
            "frame_id": f"FRAME-{index}",
            "timestamp": f"2026-12-30T00:0{index}:00",
            "video_timestamp": f"00:00:0{index}.000",
            "offset_seconds": float(index),
            "location": "North perimeter",
            "description": "Blue Ford F-150 near the perimeter.",
            "objects": ["blue Ford F-150", "truck"],
            "activity": "observed",
        }
        for index in range(1, 5)
    ]


def test_index_searches_by_object():
    index = FrameIndex()
    index.replace_frames(example_frames())

    results = index.search(object_name="truck")

    assert len(results) == 4
    assert results[0]["video_timestamp"] == "00:00:04.000"
    assert results[0]["offset_seconds"] == 4.0
    assert all("truck" in [item.lower() for item in row["objects"]] for row in results)


def test_index_object_search_ignores_hyphen_in_vehicle_name():
    index = FrameIndex()
    index.replace_frames(example_frames())

    results = index.search(object_name="Ford F150")

    assert len(results) == 4
    assert all(any("F-150" in item for item in row["objects"]) for row in results)


def test_index_searches_by_text_and_time_range():
    index = FrameIndex()
    index.replace_frames(example_frames())

    results = index.search(
        query="perimeter",
        start_time="2026-12-30T00:01:00",
        end_time="2026-12-30T00:04:00",
    )

    assert len(results) == 3
    assert all(row["location"] == "North perimeter" for row in results)


def test_index_replaces_prior_frame_samples_instead_of_duplicating_them():
    index = FrameIndex()
    frames = example_frames()
    index.replace_frames(frames)
    index.replace_frames(frames)

    assert index.count() == len(frames)


def test_index_end_time_is_exclusive_for_next_day_filtering():
    index = FrameIndex()
    index.replace_frames(example_frames())

    results = index.search(
        start_time="2026-12-30T00:00:00",
        end_time="2026-12-30T00:01:00",
    )

    assert results == []


def test_index_searches_temporal_events_by_text_object_and_time_overlap():
    index = FrameIndex()
    events = [
        {
            "event_id": "EV-1",
            "first_observed_timestamp": "00:00:10.000",
            "last_observed_timestamp": "00:00:50.000",
            "simulated_start_timestamp": "2026-12-30T12:00:10",
            "simulated_end_timestamp": "2026-12-30T12:00:50",
            "object_category": "vehicle",
            "event_type": "vehicle_stop",
            "location_zone": "Main gate",
            "description": "A vehicle remains stationary at the main gate.",
            "estimated_duration_seconds": 40,
        },
        {
            "event_id": "EV-2",
            "first_observed_timestamp": "00:02:00.000",
            "last_observed_timestamp": "00:02:10.000",
            "simulated_start_timestamp": "2026-12-30T12:02:00",
            "simulated_end_timestamp": "2026-12-30T12:02:10",
            "object_category": "person",
            "event_type": "entry",
            "location_zone": "West fence",
            "description": "A person enters the visible area.",
            "estimated_duration_seconds": 10,
        },
    ]
    index.replace_events(events)

    results = index.search_events(
        query="gate",
        object_name="VEHICLE",
        start_time="2026-12-30T12:00:30",
        end_time="2026-12-30T12:01:00",
    )

    assert [event["event_id"] for event in results] == ["EV-1"]
