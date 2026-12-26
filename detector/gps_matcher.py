"""Component 3 — GPS Matching for EcoPulse Duplicate Waste Incident Detector.

Validates coordinates, computes real-world Haversine distance in meters,
handles missing or noisy mobile GPS readings safely, and classifies proximity
using a configurable search radius.

Note: GPS proximity alone must NEVER automatically confirm a duplicate incident.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from config import settings

EARTH_RADIUS_METERS = 6_371_000.0


@dataclass(frozen=True)
class GPSMatchResult:
    status: str  # "VERY_CLOSE", "NEARBY", "BORDERLINE", "FAR", "MISSING_COORDINATES", "INVALID_COORDINATES"
    distance_meters: Optional[float]
    within_radius: bool
    search_radius_meters: float
    effective_radius_meters: float
    reason: str


def is_valid_coordinate(lat: Optional[float], lon: Optional[float]) -> bool:
    """Return True iff lat and lon are finite numbers within valid WGS84 bounds."""
    if lat is None or lon is None:
        return False
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        return False
    return -90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in meters between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_METERS * c


def match_gps(
    lat_a: Optional[float],
    lon_a: Optional[float],
    lat_b: Optional[float],
    lon_b: Optional[float],
    search_radius_meters: Optional[float] = None,
    gps_accuracy_meters: Optional[float] = None,
) -> GPSMatchResult:
    """Evaluate geographic proximity between a new report and a candidate incident."""
    radius = (
        settings.gps_search_radius_meters
        if search_radius_meters is None
        else float(search_radius_meters)
    )
    accuracy_buffer = (
        max(0.0, min(float(gps_accuracy_meters), 50.0))
        if gps_accuracy_meters is not None and math.isfinite(float(gps_accuracy_meters))
        else 0.0
    )
    effective_radius = radius + accuracy_buffer

    if lat_a is None or lon_a is None or lat_b is None or lon_b is None:
        return GPSMatchResult(
            status="MISSING_COORDINATES",
            distance_meters=None,
            within_radius=False,
            search_radius_meters=radius,
            effective_radius_meters=effective_radius,
            reason="One or both reports are missing GPS coordinates.",
        )

    if not is_valid_coordinate(lat_a, lon_a) or not is_valid_coordinate(lat_b, lon_b):
        return GPSMatchResult(
            status="INVALID_COORDINATES",
            distance_meters=None,
            within_radius=False,
            search_radius_meters=radius,
            effective_radius_meters=effective_radius,
            reason="Coordinates are outside valid latitude/longitude bounds.",
        )

    dist = round(haversine_meters(float(lat_a), float(lon_a), float(lat_b), float(lon_b)), 2)

    very_close_limit = min(25.0 + accuracy_buffer, effective_radius)
    borderline_limit = effective_radius * 1.5

    if dist <= very_close_limit:
        return GPSMatchResult(
            status="VERY_CLOSE",
            distance_meters=dist,
            within_radius=True,
            search_radius_meters=radius,
            effective_radius_meters=effective_radius,
            reason=f"Reports are {dist} m apart (very close; within {very_close_limit:.1f} m).",
        )
    if dist <= effective_radius:
        return GPSMatchResult(
            status="NEARBY",
            distance_meters=dist,
            within_radius=True,
            search_radius_meters=radius,
            effective_radius_meters=effective_radius,
            reason=f"Reports are {dist} m apart (within {effective_radius:.1f} m search radius).",
        )
    if dist <= borderline_limit:
        return GPSMatchResult(
            status="BORDERLINE",
            distance_meters=dist,
            within_radius=False,
            search_radius_meters=radius,
            effective_radius_meters=effective_radius,
            reason=f"Reports are {dist} m apart (borderline; possible mobile GPS drift).",
        )

    return GPSMatchResult(
        status="FAR",
        distance_meters=dist,
        within_radius=False,
        search_radius_meters=radius,
        effective_radius_meters=effective_radius,
        reason=f"Reports are {dist} m apart (exceeds search radius of {effective_radius:.1f} m).",
    )
