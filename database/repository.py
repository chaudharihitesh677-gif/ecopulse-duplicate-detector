"""Database repository layer for incidents, citizen reports, metadata, and match logs.

Defaults to local SQLite for development and automated testing. When configured
with PostgreSQL/PostGIS (`DATABASE_URL=postgresql+psycopg2://...`), candidate
retrieval can be accelerated with PostGIS `ST_DWithin`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from config import settings
from database.models import Base, CitizenReport, DuplicateMatch, ImageMetadata, Incident
from detector.incident_matcher import CandidateIncident, CandidatePhoto, IncidentStatus


def create_db_session_factory(database_url: Optional[str] = None):
    url = database_url or settings.database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args)
    Base.metadata.create_all(bind=engine)
    return engine, sessionmaker(bind=engine, autoflush=False, autocommit=False)


class IncidentRepository:
    """Repository encapsulating all reads/writes while preserving every citizen report."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_incident(self, incident_id: str) -> Optional[Incident]:
        return self.session.execute(
            select(Incident).where(Incident.incident_id == incident_id)
        ).scalar_one_or_none()

    def get_report_by_id(self, report_id: str) -> Optional[CitizenReport]:
        return self.session.execute(
            select(CitizenReport).where(CitizenReport.report_id == report_id)
        ).scalar_one_or_none()

    def get_report_by_idempotency_key(self, idempotency_key: str) -> Optional[CitizenReport]:
        return self.session.execute(
            select(CitizenReport).where(CitizenReport.idempotency_key == idempotency_key)
        ).scalar_one_or_none()

    def get_latest_match_for_report(self, report_id: str) -> Optional[DuplicateMatch]:
        return self.session.execute(
            select(DuplicateMatch)
            .where(DuplicateMatch.new_report_id == report_id)
            .order_by(DuplicateMatch.id.desc())
        ).scalars().first()

    def create_incident(
        self,
        incident_id: str,
        status: str = "OPEN",
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        created_at: Optional[datetime] = None,
        resolved_at: Optional[datetime] = None,
    ) -> Incident:
        now = created_at or datetime.now(timezone.utc)
        inc = Incident(
            incident_id=incident_id,
            status=status,
            latitude=latitude,
            longitude=longitude,
            created_at=now,
            updated_at=now,
            resolved_at=resolved_at,
        )
        self.session.add(inc)
        self.session.commit()
        self.session.refresh(inc)
        return inc

    def save_citizen_report(
        self,
        report_id: str,
        image_path: str,
        citizen_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        incident_id: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        reported_at: Optional[datetime] = None,
        verification_status: str = "PENDING",
    ) -> CitizenReport:
        report = CitizenReport(
            report_id=report_id,
            citizen_id=citizen_id,
            idempotency_key=idempotency_key,
            incident_id=incident_id,
            image_path=image_path,
            latitude=latitude,
            longitude=longitude,
            reported_at=reported_at or datetime.now(timezone.utc),
            verification_status=verification_status,
        )
        self.session.add(report)
        self.session.commit()
        self.session.refresh(report)
        return report

    def save_image_metadata(
        self,
        report_id: str,
        image_hash: str,
        perceptual_hash: Optional[str],
        embedding_reference: Optional[str],
        model_version: str,
    ) -> ImageMetadata:
        meta = ImageMetadata(
            report_id=report_id,
            image_hash=image_hash,
            perceptual_hash=perceptual_hash,
            embedding_reference=embedding_reference,
            model_version=model_version,
        )
        self.session.add(meta)
        self.session.commit()
        self.session.refresh(meta)
        return meta

    def record_duplicate_match(
        self,
        new_report_id: str,
        matched_incident_id: Optional[str],
        visual_score: Optional[float],
        siamese_score: Optional[float],
        gps_distance: Optional[float],
        time_difference: Optional[float],
        decision: str,
        recommended_action: str,
        reason: str,
    ) -> DuplicateMatch:
        entry = DuplicateMatch(
            new_report_id=new_report_id,
            matched_incident_id=matched_incident_id,
            visual_score=visual_score,
            siamese_score=siamese_score,
            gps_distance=gps_distance,
            time_difference=time_difference,
            decision=decision,
            recommended_action=recommended_action,
            reason=reason,
        )
        self.session.add(entry)
        self.session.commit()
        self.session.refresh(entry)
        return entry

    def link_report_to_incident(
        self,
        incident: Incident,
        report_id: str,
        citizen_id: Optional[str],
        image_path: str,
        latitude: Optional[float],
        longitude: Optional[float],
        reported_at: Optional[datetime],
        verification_status: str,
        force_reopen: bool = False,
        reason: str = "Linked to existing master incident.",
    ) -> CitizenReport:
        if incident.status in {"RESOLVED", "CLOSED"}:
            if not force_reopen:
                raise ValueError(
                    f"Incident {incident.incident_id} is {incident.status}. "
                    "Set force_reopen=True only after manual review confirms reopening."
                )
            incident.status = "REOPENED"
            incident.updated_at = datetime.now(timezone.utc)

        existing = self.get_report_by_id(report_id)
        if existing is not None:
            existing.incident_id = incident.incident_id
            existing.verification_status = verification_status
            report = existing
        else:
            report = CitizenReport(
                report_id=report_id,
                citizen_id=citizen_id,
                incident_id=incident.incident_id,
                image_path=image_path,
                latitude=latitude,
                longitude=longitude,
                reported_at=reported_at or datetime.now(timezone.utc),
                verification_status=verification_status,
            )
            self.session.add(report)

        self.session.add(
            DuplicateMatch(
                new_report_id=report_id,
                matched_incident_id=incident.incident_id,
                decision="DUPLICATE_INCIDENT",
                recommended_action="LINK_REPORT_TO_EXISTING_INCIDENT",
                reason=reason,
            )
        )
        self.session.commit()
        self.session.refresh(incident)
        self.session.refresh(report)
        return report

    def load_candidate_incidents(self, limit: int = 100) -> List[CandidateIncident]:
        """Load candidate incidents and their stored photo metadata/embeddings."""
        incidents: Sequence[Incident] = (
            self.session.execute(select(Incident).order_by(Incident.updated_at.desc()).limit(limit))
            .scalars()
            .all()
        )
        results: List[CandidateIncident] = []
        for inc in incidents:
            photos: List[CandidatePhoto] = []
            for rep in inc.reports:
                meta = rep.image_metadata
                emb_vec: Optional[np.ndarray] = None
                if meta and meta.embedding_reference:
                    emb_path = Path(meta.embedding_reference)
                    if emb_path.is_file():
                        emb_vec = np.load(emb_path)
                img_src = Path(rep.image_path) if rep.image_path and Path(rep.image_path).is_file() else None
                photos.append(
                    CandidatePhoto(
                        photo_id=rep.report_id,
                        image_source=img_src,
                        sha256=meta.image_hash if meta else None,
                        phash=meta.perceptual_hash if meta else None,
                        embedding=emb_vec,
                    )
                )
            results.append(
                CandidateIncident(
                    incident_id=inc.incident_id,
                    status=IncidentStatus(inc.status),
                    latitude=inc.latitude,
                    longitude=inc.longitude,
                    created_at=inc.created_at,
                    updated_at=inc.updated_at,
                    resolved_at=inc.resolved_at,
                    photos=photos,
                )
            )
        return results
