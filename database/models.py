"""SQLAlchemy 2.0 ORM models for EcoPulse Duplicate Waste Incident Detector.

Design notes:
- Photographs and embedding vectors are NOT stored as raw database BLOBs.
  Instead, `image_path` and `embedding_reference` store object-storage or
  local file references to keep database size, backups, and queries fast.
- Every citizen report is preserved individually in `citizen_reports`, even
  when linked to an existing master incident (`incidents.incident_id`).
- `idempotency_key` prevents duplicate processing of retried WhatsApp webhooks.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Incident(Base):
    __tablename__ = "incidents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="OPEN", index=True)
    latitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    longitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    reports: Mapped[List["CitizenReport"]] = relationship(
        back_populates="incident", cascade="all, delete-orphan"
    )
    duplicate_matches: Mapped[List["DuplicateMatch"]] = relationship(back_populates="matched_incident")

    __table_args__ = (Index("ix_incidents_lat_lon", "latitude", "longitude"),)


class CitizenReport(Base):
    __tablename__ = "citizen_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    citizen_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    report_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(128), unique=True, nullable=True, index=True)
    incident_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("incidents.incident_id", ondelete="SET NULL"), nullable=True, index=True
    )
    image_path: Mapped[str] = mapped_column(String(512), nullable=False)
    latitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    longitude: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    reported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    verification_status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")

    incident: Mapped[Optional["Incident"]] = relationship(back_populates="reports")
    image_metadata: Mapped[Optional["ImageMetadata"]] = relationship(
        back_populates="report", uselist=False, cascade="all, delete-orphan"
    )


class ImageMetadata(Base):
    __tablename__ = "image_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("citizen_reports.report_id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    image_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    perceptual_hash: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    embedding_reference: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)

    report: Mapped["CitizenReport"] = relationship(back_populates="image_metadata")


class DuplicateMatch(Base):
    __tablename__ = "duplicate_matches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    new_report_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("citizen_reports.report_id", ondelete="CASCADE"), nullable=False, index=True
    )
    matched_incident_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("incidents.incident_id", ondelete="SET NULL"), nullable=True, index=True
    )
    visual_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    siamese_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gps_distance: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    time_difference: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    decision: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    recommended_action: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    matched_incident: Mapped[Optional["Incident"]] = relationship(back_populates="duplicate_matches")
