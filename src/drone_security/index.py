"""Session-scoped SQLite frame index with simple time, object, and text search."""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any


class FrameIndex:
    """Manage a SQLite index for frame observations."""

    def __init__(self) -> None:
        self._connection = sqlite3.connect(":memory:", check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(
            """
            CREATE TABLE frames (
                frame_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                video_timestamp TEXT NOT NULL,
                offset_seconds REAL,
                location TEXT NOT NULL,
                altitude_m REAL,
                position_x_m REAL,
                position_y_m REAL,
                description TEXT NOT NULL,
                visual_location TEXT NOT NULL,
                objects_json TEXT NOT NULL,
                event_ids_json TEXT NOT NULL,
                activity TEXT NOT NULL,
                confidence REAL,
                source TEXT NOT NULL,
                telemetry_source TEXT NOT NULL,
                thumbnail BLOB
            )
            """
        )
        self._connection.execute("CREATE INDEX frame_timestamp_idx ON frames(timestamp)")
        self._connection.execute(
            """
            CREATE TABLE events (
                event_id TEXT PRIMARY KEY,
                first_observed_timestamp TEXT NOT NULL,
                last_observed_timestamp TEXT NOT NULL,
                simulated_start_timestamp TEXT,
                simulated_end_timestamp TEXT,
                object_category TEXT NOT NULL,
                event_type TEXT NOT NULL,
                location_zone TEXT,
                description TEXT NOT NULL,
                event_json TEXT NOT NULL
            )
            """
        )
        self._connection.execute(
            "CREATE INDEX event_simulated_start_idx ON events(simulated_start_timestamp)"
        )
        self._connection.commit()

    def replace_frames(self, frames: list[dict[str, Any]]) -> None:
        """Replace the current session's indexed patrol with the provided frames."""
        self._connection.execute("DELETE FROM frames")
        self._connection.executemany(
            """
            INSERT INTO frames (
                frame_id, timestamp, video_timestamp, offset_seconds, location,
                altitude_m, position_x_m, position_y_m,
                description, visual_location, objects_json, event_ids_json, activity, confidence, source,
                telemetry_source, thumbnail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    frame["frame_id"],
                    frame["timestamp"],
                    frame.get("video_timestamp", ""),
                    frame.get("offset_seconds"),
                    frame.get("location", "Unknown"),
                    frame.get("altitude_m"),
                    frame.get("position_x_m"),
                    frame.get("position_y_m"),
                    frame.get("description", ""),
                    frame.get("visual_location", "Unknown"),
                    json.dumps(frame.get("objects", [])),
                    json.dumps(frame.get("event_ids", [])),
                    frame.get("activity", "observed"),
                    frame.get("confidence"),
                    frame.get("source", "Unknown"),
                    frame.get("telemetry_source", "Unknown"),
                    frame.get("thumbnail"),
                )
                for frame in frames
            ],
        )
        self._connection.commit()

    def search(
        self,
        *,
        query: str = "",
        object_name: str = "",
        start_time: str = "",
        end_time: str = "",
    ) -> list[dict[str, Any]]:
        """Return matching frame rows, newest first; end_time is exclusive."""
        conditions: list[str] = []
        parameters: list[str] = []
        if start_time:
            conditions.append("timestamp >= ?")
            parameters.append(start_time)
        if end_time:
            conditions.append("timestamp < ?")
            parameters.append(end_time)
        if object_name:
            conditions.append(
                "REPLACE(REPLACE(LOWER(objects_json), '-', ''), ' ', '') LIKE ?"
            )
            normalized_object = re.sub(r"[\s-]+", "", object_name.lower())
            parameters.append(f"%{normalized_object}%")
        if query:
            conditions.append(
                "(LOWER(description) LIKE ? OR LOWER(location) LIKE ? "
                "OR LOWER(visual_location) LIKE ? OR LOWER(activity) LIKE ?)"
            )
            term = f"%{query.lower()}%"
            parameters.extend((term, term, term, term))
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        rows = self._connection.execute(
            f"SELECT * FROM frames {where} ORDER BY timestamp DESC, frame_id DESC",
            parameters,
        ).fetchall()
        return [
            {
                **dict(row),
                "objects": json.loads(row["objects_json"]),
                "event_ids": json.loads(row["event_ids_json"]),
            }
            for row in rows
        ]

    def replace_events(self, events: list[dict[str, Any]]) -> None:
        """Replace the current session's indexed temporal events."""
        self._connection.execute("DELETE FROM events")
        self._connection.executemany(
            """
            INSERT INTO events (
                event_id, first_observed_timestamp, last_observed_timestamp,
                simulated_start_timestamp, simulated_end_timestamp, object_category,
                event_type, location_zone, description, event_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    event["event_id"],
                    event["first_observed_timestamp"],
                    event["last_observed_timestamp"],
                    event.get("simulated_start_timestamp"),
                    event.get("simulated_end_timestamp"),
                    event.get("object_category", ""),
                    event.get("event_type", "other"),
                    event.get("location_zone"),
                    event.get("description", ""),
                    json.dumps(event),
                )
                for event in events
            ],
        )
        self._connection.commit()

    def search_events(
        self,
        *,
        query: str = "",
        object_name: str = "",
        start_time: str = "",
        end_time: str = "",
    ) -> list[dict[str, Any]]:
        """Search temporal events; time bounds use their simulated patrol timeline."""
        conditions: list[str] = []
        parameters: list[str] = []
        if start_time:
            conditions.append(
                "COALESCE(simulated_end_timestamp, simulated_start_timestamp) >= ?"
            )
            parameters.append(start_time)
        if end_time:
            conditions.append(
                "COALESCE(simulated_start_timestamp, simulated_end_timestamp) < ?"
            )
            parameters.append(end_time)
        if object_name:
            normalized = re.sub(r"[\s-]+", "", object_name.lower())
            conditions.append("REPLACE(REPLACE(LOWER(object_category), '-', ''), ' ', '') LIKE ?")
            parameters.append(f"%{normalized}%")
        if query:
            term = f"%{query.lower()}%"
            conditions.append(
                "(LOWER(description) LIKE ? OR LOWER(object_category) LIKE ? "
                "OR LOWER(event_type) LIKE ? "
                "OR LOWER(COALESCE(location_zone, '')) LIKE ?)"
            )
            parameters.extend((term, term, term, term))
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        rows = self._connection.execute(
            f"""
            SELECT event_json FROM events
            {where}
            ORDER BY COALESCE(simulated_start_timestamp, '') DESC, event_id DESC
            """,
            parameters,
        ).fetchall()
        return [json.loads(row["event_json"]) for row in rows]

    def count(self) -> int:
        """Return the number of indexed frames."""
        result = self._connection.execute("SELECT COUNT(*) FROM frames").fetchone()
        return int(result[0])
