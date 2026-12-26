"""Pydantic v2 request and response schemas for the EcoPulse Duplicate Detector API."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str
    app_env: str
    embedding_model: str
    embedding_model_version: str
    siamese_model_status: str
    database_backend: str


class DetectDuplicateResponse(BaseModel):
    report_id: str
    decision: str
    matched_incident_id: Optional[str] = None
    visual_similarity: Optional[float] = None
    siamese_similarity: Optional[float] = None
    siamese_status: str
    hash_match: str
    gps_distance_meters: Optional[float] = None
    gps_status: Optional[str] = None
    time_difference_minutes: Optional[float] = None
    time_status: Optional[str] = None
    incident_status: Optional[str] = None
    reason: str
    recommended_action: str
    idempotent_replay: bool = False


class CitizenReportOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    report_id: str
    citizen_id: Optional[str] = None
    incident_id: Optional[str] = None
    image_path: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    reported_at: datetime
    verification_status: str


class DuplicateMatchOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    new_report_id: str
    matched_incident_id: Optional[str] = None
    visual_score: Optional[float] = None
    siamese_score: Optional[float] = None
    gps_distance: Optional[float] = None
    time_difference: Optional[float] = None
    decision: str
    recommended_action: str
    reason: str
    created_at: datetime


class IncidentDetailResponse(BaseModel):
    incident_id: str
    status: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    created_at: datetime
    updated_at: datetime
    resolved_at: Optional[datetime] = None
    reports: List[CitizenReportOut] = Field(default_factory=list)
    duplicate_matches: List[DuplicateMatchOut] = Field(default_factory=list)


class LinkReportRequest(BaseModel):
    report_id: str = Field(..., min_length=1, max_length=64)
    citizen_id: Optional[str] = Field(default=None, max_length=128)
    image_path: str = Field(default="external_reference", max_length=512)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    reported_at: Optional[datetime] = None
    verification_status: str = Field(default="LINKED_DUPLICATE", max_length=32)
    force_reopen: bool = Field(
        default=False,
        description="Must be True to link a report to a RESOLVED/CLOSED incident (reopening it).",
    )
    reason: str = Field(default="Linked to existing master incident.", max_length=500)


class LinkReportResponse(BaseModel):
    status: str
    incident_id: str
    incident_status: str
    report_id: str
    total_linked_reports: int
    message: str
