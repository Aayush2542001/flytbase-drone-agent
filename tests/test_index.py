from src.drone_security.index import FrameIndex


def example_frames():
    return [
        {
            "frame_id": f"FRAME-{index}",
            "timestamp": f"2026-12-30T00:0{index}:00",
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


def test_index_replaces_prior_patrol_instead_of_duplicating_frames():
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
