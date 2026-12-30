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
                location TEXT NOT NULL,
                altitude_m REAL,
                position_x_m REAL,
                position_y_m REAL,
                description TEXT NOT NULL,
                objects_json TEXT NOT NULL,
                activity TEXT NOT NULL,
                confidence REAL,
                source TEXT NOT NULL,
                telemetry_source TEXT NOT NULL,
                thumbnail BLOB
            )
            """
        )
        self._connection.execute("CREATE INDEX frame_timestamp_idx ON frames(timestamp)")
        self._connection.commit()

    def replace_frames(self, frames: list[dict[str, Any]]) -> None:
        """Replace the current session's indexed patrol with the provided frames."""
        self._connection.execute("DELETE FROM frames")
        self._connection.executemany(
            """
            INSERT INTO frames (
                frame_id, timestamp, location, altitude_m, position_x_m, position_y_m,
                description, objects_json, activity, confidence, source,
                telemetry_source, thumbnail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    frame["frame_id"],
                    frame["timestamp"],
                    frame.get("location", "Unknown"),
                    frame.get("altitude_m"),
                    frame.get("position_x_m"),
                    frame.get("position_y_m"),
                    frame.get("description", ""),
                    json.dumps(frame.get("objects", [])),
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
                "(LOWER(description) LIKE ? OR LOWER(location) LIKE ? OR LOWER(activity) LIKE ?)"
            )
            term = f"%{query.lower()}%"
            parameters.extend((term, term, term))
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        rows = self._connection.execute(
            f"SELECT * FROM frames {where} ORDER BY timestamp DESC, frame_id DESC",
            parameters,
        ).fetchall()
        return [
            {
                **dict(row),
                "objects": json.loads(row["objects_json"]),
            }
            for row in rows
        ]

    def count(self) -> int:
        """Return the number of indexed frames."""
        result = self._connection.execute("SELECT COUNT(*) FROM frames").fetchone()
        return int(result[0])
