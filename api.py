"""FastAPI application for EcoPulse AI — Duplicate Waste Incident Detector.

Required endpoints:
- GET  /health
- POST /detect-duplicate
- GET  /incidents/{incident_id}
- POST /incidents/{incident_id}/link-report
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from config import settings
from database.repository import IncidentRepository, create_db_session_factory
from database.schemas import (
    CitizenReportOut,
    DetectDuplicateResponse,
    DuplicateMatchOut,
    HealthResponse,
    IncidentDetailResponse,
    LinkReportRequest,
    LinkReportResponse,
)
from detector.decision_engine import Decision, DuplicateDecisionEngine
from detector.embedding_extractor import ImageEmbeddingExtractor
from detector.image_hash import compute_image_hashes
from detector.incident_matcher import (
    CandidateIncident,
    CandidatePhoto,
    IncidentMatcher,
    IncidentStatus,
    NewReportInput,
)
from detector.siamese_predictor import SiamesePredictor
from detector.time_matcher import parse_timestamp

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ecopulse.duplicate_detector")


def create_app(
    database_url: Optional[str] = None,
    storage_dir: Optional[Path] = None,
    embedding_extractor: Optional[ImageEmbeddingExtractor] = None,
    siamese_predictor: Optional[SiamesePredictor] = None,
) -> FastAPI:
    app = FastAPI(
        title="EcoPulse AI — Duplicate Waste Incident Detector",
        version="1.0.0",
        description="Cross-angle duplicate waste incident detection API for Indian Municipal Councils.",
    )

    resolved_storage = Path(storage_dir or settings.image_storage_dir)
    resolved_storage.mkdir(parents=True, exist_ok=True)
    emb_cache_dir = resolved_storage / "embeddings"
    emb_cache_dir.mkdir(parents=True, exist_ok=True)

    engine, session_local = create_db_session_factory(database_url or settings.database_url)
    app.state.db_engine = engine

    extractor = embedding_extractor or ImageEmbeddingExtractor(
        model_name=settings.embedding_model_name,
        cache_dir=emb_cache_dir,
    )
    predictor = siamese_predictor or SiamesePredictor(
        checkpoint_path=settings.model_weights_dir / "siamese_best.pt"
    )
    matcher = IncidentMatcher(embedding_extractor=extractor, siamese_predictor=predictor)
    decision_engine = DuplicateDecisionEngine(matcher=matcher)

    db_backend = "postgresql" if (database_url or settings.database_url).startswith("postgresql") else "sqlite"

    def get_db():
        db = session_local()
        try:
            yield db
        finally:
            db.close()

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            app_env=settings.app_env,
            embedding_model=extractor.model_name,
            embedding_model_version=extractor.model_version,
            siamese_model_status=predictor.model_version if predictor.is_trained else "MODEL_NOT_TRAINED",
            database_backend=db_backend,
        )

    @app.post("/detect-duplicate", response_model=DetectDuplicateResponse)
    async def detect_duplicate(
        image: UploadFile = File(...),
        report_id: str = Form(...),
        citizen_id: Optional[str] = Form(default=None),
        latitude: Optional[float] = Form(default=None),
        longitude: Optional[float] = Form(default=None),
        reported_at: Optional[str] = Form(default=None),
        gps_accuracy_meters: Optional[float] = Form(default=None),
        idempotency_key: Optional[str] = Form(default=None),
        candidates_json: Optional[str] = Form(default=None),
        db: Session = Depends(get_db),
    ) -> DetectDuplicateResponse:
        repo = IncidentRepository(db)

        if idempotency_key:
            existing_rep = repo.get_report_by_idempotency_key(idempotency_key)
            if existing_rep is not None:
                prev_match = repo.get_latest_match_for_report(existing_rep.report_id)
                if prev_match is not None:
                    return DetectDuplicateResponse(
                        report_id=existing_rep.report_id,
                        decision=prev_match.decision,
                        matched_incident_id=prev_match.matched_incident_id,
                        visual_similarity=prev_match.visual_score,
                        siamese_similarity=prev_match.siamese_score,
                        siamese_status=predictor.model_version if predictor.is_trained else "MODEL_NOT_TRAINED",
                        hash_match="CACHED_REPLAY",
                        gps_distance_meters=prev_match.gps_distance,
                        gps_status=None,
                        time_difference_minutes=prev_match.time_difference,
                        time_status=None,
                        incident_status=None,
                        reason=prev_match.reason,
                        recommended_action=prev_match.recommended_action,
                        idempotent_replay=True,
                    )

        filename = image.filename or "upload.jpg"
        suffix = Path(filename).suffix.lower() or ".jpg"
        if suffix not in settings.allowed_image_extensions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file extension '{suffix}'. Allowed: {settings.allowed_image_extensions}",
            )

        raw_bytes = await image.read()
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded image is empty.")
        if len(raw_bytes) > settings.max_image_size_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds maximum allowed size of {settings.max_image_size_mb} MB.",
            )

        hash_res = compute_image_hashes(raw_bytes)
        if hash_res.status != "OK":
            logger.warning("Rejected invalid image for report_id=%s status=%s", report_id, hash_res.status)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid or corrupted image: {hash_res.status}",
            )

        emb_res = extractor.extract(raw_bytes)
        if emb_res.status != "OK" or emb_res.embedding is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Embedding extraction failed: {emb_res.status}",
            )

        candidates: List[CandidateIncident]
        if candidates_json:
            try:
                raw_cands = json.loads(candidates_json)
                candidates = [
                    CandidateIncident(
                        incident_id=c["incident_id"],
                        status=IncidentStatus(str(c.get("status", "OPEN")).upper()),
                        latitude=c.get("latitude"),
                        longitude=c.get("longitude"),
                        created_at=c.get("created_at"),
                        updated_at=c.get("updated_at"),
                        resolved_at=c.get("resolved_at"),
                        photos=[
                            CandidatePhoto(
                                photo_id=p.get("photo_id", "photo"),
                                image_source=Path(p["image_path"]) if p.get("image_path") else None,
                                sha256=p.get("sha256"),
                                phash=p.get("phash"),
                            )
                            for p in c.get("photos", [])
                        ],
                    )
                    for c in raw_cands
                ]
            except (ValueError, KeyError, TypeError) as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid candidates_json payload: {exc}",
                )
        else:
            candidates = repo.load_candidate_incidents()

        report_dt = parse_timestamp(reported_at) or datetime.now(timezone.utc)
        report_input = NewReportInput(
            report_id=report_id,
            image_source=raw_bytes,
            latitude=latitude,
            longitude=longitude,
            reported_at=report_dt,
            gps_accuracy_meters=gps_accuracy_meters,
        )

        decision_result = decision_engine.decide(report_input, candidates)

        safe_report_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in report_id)
        saved_image_path = resolved_storage / f"{safe_report_name}{suffix}"
        saved_image_path.write_bytes(raw_bytes)
        saved_emb_path = emb_cache_dir / f"{safe_report_name}.npy"
        np.save(saved_emb_path, emb_res.embedding)

        if repo.get_report_by_id(report_id) is None:
            assigned_incident_id: Optional[str] = None
            if decision_result.decision == Decision.NEW_INCIDENT:
                assigned_incident_id = f"EP_{safe_report_name}"
                if repo.get_incident(assigned_incident_id) is None:
                    repo.create_incident(
                        incident_id=assigned_incident_id,
                        status="OPEN",
                        latitude=latitude,
                        longitude=longitude,
                        created_at=report_dt,
                    )
            elif (
                decision_result.decision == Decision.DUPLICATE_INCIDENT
                and decision_result.matched_incident_id
                and repo.get_incident(decision_result.matched_incident_id) is not None
            ):
                assigned_incident_id = decision_result.matched_incident_id

            repo.save_citizen_report(
                report_id=report_id,
                citizen_id=citizen_id,
                idempotency_key=idempotency_key,
                incident_id=assigned_incident_id,
                image_path=str(saved_image_path),
                latitude=latitude,
                longitude=longitude,
                reported_at=report_dt,
                verification_status=decision_result.decision.value,
            )
            repo.save_image_metadata(
                report_id=report_id,
                image_hash=hash_res.sha256 or "",
                perceptual_hash=hash_res.phash,
                embedding_reference=str(saved_emb_path),
                model_version=emb_res.model_version,
            )
            matched_fk = (
                decision_result.matched_incident_id
                if (
                    decision_result.matched_incident_id
                    and repo.get_incident(decision_result.matched_incident_id) is not None
                )
                else None
            )
            repo.record_duplicate_match(
                new_report_id=report_id,
                matched_incident_id=matched_fk,
                visual_score=decision_result.visual_similarity,
                siamese_score=decision_result.siamese_similarity,
                gps_distance=decision_result.gps_distance_meters,
                time_difference=decision_result.time_difference_minutes,
                decision=decision_result.decision.value,
                recommended_action=decision_result.recommended_action.value,
                reason=decision_result.reason,
            )

        logger.info(
            "Duplicate decision report_id=%s decision=%s matched=%s",
            report_id,
            decision_result.decision.value,
            decision_result.matched_incident_id,
        )
        return DetectDuplicateResponse(
            report_id=report_id,
            **decision_result.to_dict(),
            idempotent_replay=False,
        )

    @app.get("/incidents/{incident_id}", response_model=IncidentDetailResponse)
    def get_incident(incident_id: str, db: Session = Depends(get_db)) -> IncidentDetailResponse:
        repo = IncidentRepository(db)
        inc = repo.get_incident(incident_id)
        if inc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Incident '{incident_id}' not found.",
            )
        return IncidentDetailResponse(
            incident_id=inc.incident_id,
            status=inc.status,
            latitude=inc.latitude,
            longitude=inc.longitude,
            created_at=inc.created_at,
            updated_at=inc.updated_at,
            resolved_at=inc.resolved_at,
            reports=[CitizenReportOut.model_validate(r) for r in inc.reports],
            duplicate_matches=[DuplicateMatchOut.model_validate(m) for m in inc.duplicate_matches],
        )

    @app.post("/incidents/{incident_id}/link-report", response_model=LinkReportResponse)
    def link_report(
        incident_id: str,
        payload: LinkReportRequest,
        db: Session = Depends(get_db),
    ) -> LinkReportResponse:
        repo = IncidentRepository(db)
        inc = repo.get_incident(incident_id)
        if inc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Incident '{incident_id}' not found.",
            )
        try:
            repo.link_report_to_incident(
                incident=inc,
                report_id=payload.report_id,
                citizen_id=payload.citizen_id,
                image_path=payload.image_path,
                latitude=payload.latitude,
                longitude=payload.longitude,
                reported_at=payload.reported_at,
                verification_status=payload.verification_status,
                force_reopen=payload.force_reopen,
                reason=payload.reason,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))

        return LinkReportResponse(
            status="linked",
            incident_id=inc.incident_id,
            incident_status=inc.status,
            report_id=payload.report_id,
            total_linked_reports=len(inc.reports),
            message=f"Citizen report '{payload.report_id}' linked to master incident '{inc.incident_id}'.",
        )

    return app


app = create_app()
