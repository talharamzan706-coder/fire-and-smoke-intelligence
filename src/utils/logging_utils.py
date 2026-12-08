"""Event logging and consecutive-frame alert debouncing utilities."""

from __future__ import annotations

import csv
import time
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

EVENT_FIELDS = [
    "event_id",
    "timestamp",
    "source_type",
    "source_name",
    "detected_class",
    "confidence",
    "bounding_box",
    "review_status",
]


@dataclass
class DetectionEvent:
    """Structured fire/smoke detection event matching the README schema."""

    event_id: str
    timestamp: str
    source_type: str
    source_name: str
    detected_class: str
    confidence: float
    bounding_box: str
    review_status: str = "Pending Review"


class AlertTracker:
    """Require consecutive-frame detections and apply cooldown before alerting."""

    def __init__(self, consecutive_frames: int = 3, cooldown_seconds: float = 5.0):
        self.consecutive_frames = max(1, int(consecutive_frames))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._streak: dict[str, int] = {}
        self._last_alert_time: dict[str, float] = {}

    def update(
        self, detected_classes: Iterable[str], now: float | None = None
    ) -> list[str]:
        """Return classes that satisfy consecutive-frame and cooldown rules."""
        current_time = time.monotonic() if now is None else now
        active = {cls.lower() for cls in detected_classes}
        triggered: list[str] = []

        for cls in list(self._streak.keys()):
            if cls not in active:
                self._streak[cls] = 0

        for cls in sorted(active):
            self._streak[cls] = self._streak.get(cls, 0) + 1
            if self._streak[cls] >= self.consecutive_frames:
                last_time = self._last_alert_time.get(cls, -1e9)
                if (current_time - last_time) >= self.cooldown_seconds:
                    triggered.append(cls)
                    self._last_alert_time[cls] = current_time

        return triggered


class EventLogger:
    """Persist and load detection events in CSV format."""

    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            self._write_header()

    def _write_header(self) -> None:
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS)
            writer.writeheader()

    def log_detection(
        self,
        source_type: str,
        source_name: str,
        detected_class: str,
        confidence: float,
        bounding_box: list[float] | tuple[float, ...],
        review_status: str = "Pending Review",
    ) -> DetectionEvent:
        """Append a single detection event to the CSV log."""
        event = DetectionEvent(
            event_id=uuid.uuid4().hex[:10].upper(),
            timestamp=datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
            source_type=source_type,
            source_name=source_name,
            detected_class=detected_class,
            confidence=round(float(confidence), 4),
            bounding_box=str([round(float(v), 1) for v in bounding_box]),
            review_status=review_status,
        )
        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS)
            writer.writerow(asdict(event))
        return event

    def load_events(self) -> pd.DataFrame:
        """Return all logged events as a DataFrame."""
        if not self.csv_path.exists():
            return pd.DataFrame(columns=EVENT_FIELDS)
        df = pd.read_csv(self.csv_path)
        return df

    def update_review_status(self, event_id: str, new_status: str) -> bool:
        """Update the review status of a logged event by ID."""
        df = self.load_events()
        if df.empty or event_id not in set(df["event_id"].astype(str)):
            return False
        df.loc[df["event_id"].astype(str) == event_id, "review_status"] = new_status
        df.to_csv(self.csv_path, index=False)
        return True
