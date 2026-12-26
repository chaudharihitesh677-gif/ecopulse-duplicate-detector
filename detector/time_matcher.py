"""Component 4 — Time Matching for EcoPulse Duplicate Waste Incident Detector.

Compares timezone-aware timestamps between a new citizen report and an existing
incident using a configurable time window. Handles missing, naive, or invalid
timestamps safely without crashing.

Note: Time proximity alone must NEVER confirm a duplicate incident.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Union

from config import settings

TimestampInput = Union[datetime, str, None]


@dataclass(frozen=True)
class TimeMatchResult:
    status: str  # "IMMEDIATE", "WITHIN_WINDOW", "OUTSIDE_WINDOW", "CLOCK_SKEW", "MISSING_TIMESTAMP", "INVALID_TIMESTAMP"
    time_difference_minutes: Optional[float]
    incident_age_hours: Optional[float]
    within_window: bool
    window_hours: float
    reason: str


def parse_timestamp(value: TimestampInput) -> Optional[datetime]:
    """Parse an ISO-8601 string or datetime into a timezone-aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def match_time(
    new_report_time: TimestampInput,
    incident_reference_time: TimestampInput,
    incident_created_at: TimestampInput = None,
    time_window_hours: Optional[float] = None,
    immediate_minutes: float = 60.0,
) -> TimeMatchResult:
    """Compare a new report timestamp against an existing incident timestamp."""
    window_hours = (
        settings.time_window_hours
        if time_window_hours is None
        else float(time_window_hours)
    )

    if new_report_time is None or incident_reference_time is None:
        return TimeMatchResult(
            status="MISSING_TIMESTAMP",
            time_difference_minutes=None,
            incident_age_hours=None,
            within_window=False,
            window_hours=window_hours,
            reason="One or both timestamps are missing.",
        )

    dt_new = parse_timestamp(new_report_time)
    dt_ref = parse_timestamp(incident_reference_time)
    if dt_new is None or dt_ref is None:
        return TimeMatchResult(
            status="INVALID_TIMESTAMP",
            time_difference_minutes=None,
            incident_age_hours=None,
            within_window=False,
            window_hours=window_hours,
            reason="Could not parse timestamp as valid ISO-8601 datetime.",
        )

    dt_created = parse_timestamp(incident_created_at) if incident_created_at is not None else dt_ref
    age_hours = (
        round(max(0.0, (dt_new - dt_created).total_seconds() / 3600.0), 2)
        if dt_created is not None
        else None
    )

    diff_seconds = (dt_new - dt_ref).total_seconds()
    diff_minutes = round(diff_seconds / 60.0, 2)

    if diff_minutes < -5.0:
        return TimeMatchResult(
            status="CLOCK_SKEW",
            time_difference_minutes=diff_minutes,
            incident_age_hours=age_hours,
            within_window=False,
            window_hours=window_hours,
            reason=f"New report timestamp precedes incident timestamp by {abs(diff_minutes):.1f} minutes.",
        )

    abs_minutes = abs(diff_minutes)
    window_minutes = window_hours * 60.0

    if abs_minutes <= immediate_minutes:
        return TimeMatchResult(
            status="IMMEDIATE",
            time_difference_minutes=round(abs_minutes, 2),
            incident_age_hours=age_hours,
            within_window=True,
            window_hours=window_hours,
            reason=f"Reported {abs_minutes:.1f} minutes apart (immediate window <= {immediate_minutes:.0f} min).",
        )

    if abs_minutes <= window_minutes:
        return TimeMatchResult(
            status="WITHIN_WINDOW",
            time_difference_minutes=round(abs_minutes, 2),
            incident_age_hours=age_hours,
            within_window=True,
            window_hours=window_hours,
            reason=f"Reported {abs_minutes:.1f} minutes apart (within {window_hours:.1f} h window).",
        )

    return TimeMatchResult(
        status="OUTSIDE_WINDOW",
        time_difference_minutes=round(abs_minutes, 2),
        incident_age_hours=age_hours,
        within_window=False,
        window_hours=window_hours,
        reason=f"Reported {abs_minutes:.1f} minutes apart (outside {window_hours:.1f} h window).",
    )
