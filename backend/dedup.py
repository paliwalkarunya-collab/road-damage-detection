"""Duplicate report suppression (Haversine + time cooldown) and SQLite persistence."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "data" / "reports.db"
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots"
EARTH_RADIUS_M = 6_371_000.0


def haversine_distance_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 GPS coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_M * c


def _parse_utc_timestamp(ts_str: str | None = None) -> datetime:
    """Parse an ISO-8601 timestamp string or return current UTC time."""
    if not ts_str:
        return datetime.now(timezone.utc)
    normalized = ts_str.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def select_primary_damage(detections: list[dict[str, Any]]) -> tuple[str, float]:
    """Return (primary_class_name, max_confidence_for_primary_class) from detections."""
    if not detections:
        return ("none", 0.0)

    area_by_class: dict[str, float] = {}
    max_conf_by_class: dict[str, float] = {}
    for det in detections:
        cls_name = str(det["class_name"])
        area_by_class[cls_name] = area_by_class.get(cls_name, 0.0) + float(det.get("area_pct", 0.0))
        max_conf_by_class[cls_name] = max(
            max_conf_by_class.get(cls_name, 0.0), float(det.get("confidence", 0.0))
        )

    primary_cls = max(
        area_by_class,
        key=lambda cls_name: (area_by_class[cls_name], max_conf_by_class[cls_name]),
    )
    return (primary_cls, round(max_conf_by_class[primary_cls], 4))


class DeduplicationGuard:
    """Guards GPS defect logging against duplicate frame-to-frame reports and persists snapshots."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        snapshots_dir: str | Path = DEFAULT_SNAPSHOTS_DIR,
        distance_m: float = 12.0,
        cooldown_sec: float = 15.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.snapshots_dir = Path(snapshots_dir)
        self.distance_m = distance_m
        self.cooldown_sec = cooldown_sec
        self._lock = threading.Lock()

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    damage_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    area_pct REAL NOT NULL,
                    lat REAL,
                    lng REAL,
                    timestamp TEXT NOT NULL,
                    image_url TEXT NOT NULL,
                    pothole_count INTEGER NOT NULL,
                    crack_count INTEGER NOT NULL,
                    detection_count INTEGER NOT NULL DEFAULT 0,
                    detections_json TEXT,
                    source TEXT NOT NULL DEFAULT 'live',
                    privacy_blur_json TEXT
                )
                """
            )
            existing_cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(reports)").fetchall()
            }
            migrations = {
                "detection_count": "INTEGER NOT NULL DEFAULT 0",
                "detections_json": "TEXT",
                "source": "TEXT NOT NULL DEFAULT 'live'",
                "privacy_blur_json": "TEXT",
            }
            for col_name, col_def in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE reports ADD COLUMN {col_name} {col_def}")
            conn.commit()

    @staticmethod
    def _parse_json_field(raw: Any, default: Any) -> Any:
        if not raw:
            return default
        try:
            return json.loads(str(raw))
        except (ValueError, TypeError):
            return default

    @classmethod
    def _row_to_dict(cls, row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        pothole_count = int(row["pothole_count"])
        crack_count = int(row["crack_count"])
        raw_det_count = int(row["detection_count"]) if "detection_count" in keys and row["detection_count"] is not None else 0
        detections = cls._parse_json_field(row["detections_json"] if "detections_json" in keys else None, [])
        if not isinstance(detections, list):
            detections = []
        detection_count = raw_det_count or len(detections) or (pothole_count + crack_count)
        privacy_blur = cls._parse_json_field(
            row["privacy_blur_json"] if "privacy_blur_json" in keys else None,
            {"faces_blurred": 0, "plates_blurred": 0},
        )
        if not isinstance(privacy_blur, dict):
            privacy_blur = {"faces_blurred": 0, "plates_blurred": 0}
        source = str(row["source"]) if "source" in keys and row["source"] else "live"

        return {
            "id": int(row["id"]),
            "damage_type": str(row["damage_type"]),
            "severity": str(row["severity"]),
            "confidence": float(row["confidence"]),
            "area_pct": float(row["area_pct"]),
            "lat": float(row["lat"]) if row["lat"] is not None else None,
            "lng": float(row["lng"]) if row["lng"] is not None else None,
            "timestamp": str(row["timestamp"]),
            "image_url": str(row["image_url"]),
            "pothole_count": pothole_count,
            "crack_count": crack_count,
            "detection_count": detection_count,
            "detections": detections,
            "source": source,
            "privacy_blur": privacy_blur,
        }

    def _is_duplicate_locked(
        self,
        conn: sqlite3.Connection,
        damage_type: str,
        lat: float | None,
        lng: float | None,
        event_dt: datetime,
    ) -> bool:
        rows = conn.execute(
            "SELECT lat, lng, timestamp FROM reports WHERE damage_type = ?",
            (damage_type,),
        ).fetchall()

        has_gps = lat is not None and lng is not None
        for row in rows:
            prev_lat = row["lat"]
            prev_lng = row["lng"]
            prev_dt = _parse_utc_timestamp(row["timestamp"])

            if has_gps and prev_lat is not None and prev_lng is not None:
                dist = haversine_distance_m(lat, lng, float(prev_lat), float(prev_lng))
                if dist <= self.distance_m:
                    return True
            else:
                elapsed = abs((event_dt - prev_dt).total_seconds())
                if elapsed <= self.cooldown_sec:
                    return True

        return False

    def is_duplicate(
        self,
        damage_type: str,
        lat: float | None,
        lng: float | None,
        timestamp: str | None = None,
    ) -> bool:
        """Check whether a new report of ``damage_type`` should be suppressed."""
        event_dt = _parse_utc_timestamp(timestamp)
        with self._lock, self._connect() as conn:
            return self._is_duplicate_locked(conn, damage_type, lat, lng, event_dt)

    def create_report_if_unique(
        self,
        damage_type: str,
        severity: str,
        confidence: float,
        area_pct: float,
        pothole_count: int,
        crack_count: int,
        lat: float | None,
        lng: float | None,
        snapshot_builder: Any,
        timestamp: str | None = None,
        *,
        bypass_dedup: bool = False,
        detections_meta: list[dict[str, Any]] | None = None,
        source: str = "live",
        privacy_blur: dict[str, int] | None = None,
    ) -> dict[str, Any] | None:
        """
        Atomically verify uniqueness (unless ``bypass_dedup=True``), save snapshot, and insert report row.

        ``snapshot_builder`` is a zero-arg callable returning JPEG bytes so masked snapshots are
        only rendered when the report is actually accepted.
        """
        event_dt = _parse_utc_timestamp(timestamp)
        iso_ts = event_dt.isoformat()

        compact_detections = [
            {
                "class_name": str(d.get("class_name", "")),
                "confidence": round(float(d.get("confidence", 0.0)), 4),
                "area_pct": round(float(d.get("area_pct", 0.0)), 4),
            }
            for d in (detections_meta or [])
        ]
        det_count = len(compact_detections) if compact_detections else (int(pothole_count) + int(crack_count))
        blur_payload = privacy_blur or {"faces_blurred": 0, "plates_blurred": 0}

        with self._lock, self._connect() as conn:
            if not bypass_dedup and self._is_duplicate_locked(conn, damage_type, lat, lng, event_dt):
                return None

            snapshot_bytes: bytes = snapshot_builder()
            filename = f"report_{event_dt.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.jpg"
            snapshot_path = self.snapshots_dir / filename
            snapshot_path.write_bytes(snapshot_bytes)
            image_url = f"/snapshots/{filename}"

            cur = conn.execute(
                """
                INSERT INTO reports (
                    damage_type, severity, confidence, area_pct,
                    lat, lng, timestamp, image_url, pothole_count, crack_count,
                    detection_count, detections_json, source, privacy_blur_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    damage_type,
                    severity,
                    round(float(confidence), 4),
                    round(float(area_pct), 4),
                    lat,
                    lng,
                    iso_ts,
                    image_url,
                    int(pothole_count),
                    int(crack_count),
                    det_count,
                    json.dumps(compact_detections),
                    source,
                    json.dumps(blur_payload),
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM reports WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def list_reports(self) -> list[dict[str, Any]]:
        """Return all persisted reports ordered newest first."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reports ORDER BY timestamp DESC, id DESC"
            ).fetchall()
            return [self._row_to_dict(row) for row in rows]

    def delete_report(self, report_id: int) -> dict[str, Any] | None:
        """Delete a single report by ID and remove its snapshot file if inside snapshots_dir."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM reports WHERE id = ?",
                (int(report_id),),
            ).fetchone()
            if row is None:
                return None
            deleted = self._row_to_dict(row)
            conn.execute("DELETE FROM reports WHERE id = ?", (int(report_id),))
            conn.commit()

        image_url = deleted.get("image_url", "")
        if image_url:
            snap_name = Path(image_url).name
            snap_path = (self.snapshots_dir / snap_name).resolve()
            if snap_path.parent == self.snapshots_dir.resolve() and snap_path.is_file():
                snap_path.unlink(missing_ok=True)
        return deleted

    def clear_reports(self) -> int:
        """Delete all saved reports and snapshot files; return count of deleted rows."""
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM reports")
            conn.commit()
            deleted = int(cur.rowcount if cur.rowcount is not None else 0)

            for snap in self.snapshots_dir.glob("*"):
                if snap.is_file():
                    snap.unlink(missing_ok=True)
            return deleted
