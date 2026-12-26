"""Component 5 — Incident Matching for EcoPulse Duplicate Waste Incident Detector.

Evaluates a new citizen waste report against candidate municipal incidents by
combining:
- Exact / perceptual image hashing (SHA-256 + pHash)
- Pre-trained image embedding similarity
- Custom Siamese Network prediction (when trained)
- GPS matching
- Time matching
- Incident lifecycle status (OPEN, ASSIGNED, IN_PROGRESS, RESOLVED, REOPENED, CLOSED)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

from detector.embedding_extractor import ImageEmbeddingExtractor, cosine_similarity
from detector.gps_matcher import GPSMatchResult, match_gps
from detector.image_hash import ImageHashResult, compare_hashes, compute_image_hashes
from detector.siamese_predictor import SiamesePrediction, SiamesePredictor
from detector.time_matcher import TimeMatchResult, match_time

ImageInput = Union[str, Path, bytes]


class IncidentStatus(str, Enum):
    OPEN = "OPEN"
    ASSIGNED = "ASSIGNED"
    IN_PROGRESS = "IN_PROGRESS"
    RESOLVED = "RESOLVED"
    REOPENED = "REOPENED"
    CLOSED = "CLOSED"


ACTIVE_STATUSES = {
    IncidentStatus.OPEN,
    IncidentStatus.ASSIGNED,
    IncidentStatus.IN_PROGRESS,
    IncidentStatus.REOPENED,
}

INACTIVE_STATUSES = {
    IncidentStatus.RESOLVED,
    IncidentStatus.CLOSED,
}


@dataclass(frozen=True)
class CandidatePhoto:
    photo_id: str
    image_source: Optional[ImageInput] = None
    sha256: Optional[str] = None
    phash: Optional[str] = None
    embedding: Optional[np.ndarray] = None


@dataclass(frozen=True)
class CandidateIncident:
    incident_id: str
    status: IncidentStatus
    latitude: Optional[float]
    longitude: Optional[float]
    created_at: Union[datetime, str, None]
    updated_at: Union[datetime, str, None] = None
    resolved_at: Union[datetime, str, None] = None
    photos: Sequence[CandidatePhoto] = field(default_factory=tuple)


@dataclass(frozen=True)
class NewReportInput:
    report_id: str
    image_source: ImageInput
    latitude: Optional[float]
    longitude: Optional[float]
    reported_at: Union[datetime, str, None]
    gps_accuracy_meters: Optional[float] = None


@dataclass(frozen=True)
class CandidateEvidence:
    incident_id: str
    incident_status: IncidentStatus
    is_active: bool
    matched_photo_id: Optional[str]
    exact_hash_match: bool
    near_hash_match: bool
    phash_distance: Optional[int]
    embedding_similarity: Optional[float]
    siamese_similarity: Optional[float]
    siamese_status: str
    gps_result: GPSMatchResult
    time_result: TimeMatchResult


class IncidentMatcher:
    """Combines all 5 evidence signals across candidate municipal incidents."""

    def __init__(
        self,
        embedding_extractor: Optional[ImageEmbeddingExtractor] = None,
        siamese_predictor: Optional[SiamesePredictor] = None,
        gps_radius_meters: Optional[float] = None,
        time_window_hours: Optional[float] = None,
    ) -> None:
        self.embedding_extractor = embedding_extractor or ImageEmbeddingExtractor()
        self.siamese_predictor = siamese_predictor or SiamesePredictor()
        self.gps_radius_meters = gps_radius_meters
        self.time_window_hours = time_window_hours

    def evaluate_candidates(
        self,
        report: NewReportInput,
        candidates: Sequence[CandidateIncident],
    ) -> tuple[str, List[CandidateEvidence]]:
        """Return (query_image_status, list_of_candidate_evidence) sorted best-first."""
        query_hash = compute_image_hashes(report.image_source)
        if query_hash.status != "OK":
            return query_hash.status, []

        query_emb_res = self.embedding_extractor.extract(report.image_source)
        if query_emb_res.status != "OK" or query_emb_res.embedding is None:
            return query_emb_res.status, []

        evidences: List[CandidateEvidence] = []

        for inc in candidates:
            status_enum = (
                inc.status
                if isinstance(inc.status, IncidentStatus)
                else IncidentStatus(str(inc.status).upper())
            )
            gps_res = match_gps(
                report.latitude,
                report.longitude,
                inc.latitude,
                inc.longitude,
                search_radius_meters=self.gps_radius_meters,
                gps_accuracy_meters=report.gps_accuracy_meters,
            )
            ref_time = inc.updated_at or inc.created_at
            time_res = match_time(
                report.reported_at,
                ref_time,
                incident_created_at=inc.created_at,
                time_window_hours=self.time_window_hours,
            )

            best_photo_id: Optional[str] = None
            best_exact = False
            best_near = False
            best_phash_dist: Optional[int] = None
            best_emb_sim: Optional[float] = None
            best_siam_sim: Optional[float] = None
            best_siam_status = (
                "MODEL_NOT_TRAINED" if not self.siamese_predictor.is_trained else "NOT_RUN"
            )
            best_rank_key = (-1, -1, -2.0)

            for photo in inc.photos:
                cand_hash = (
                    ImageHashResult(status="OK", sha256=photo.sha256, phash=photo.phash)
                    if (photo.sha256 or photo.phash)
                    else (
                        compute_image_hashes(photo.image_source)
                        if photo.image_source is not None
                        else ImageHashResult(status="NOT_FOUND")
                    )
                )
                h_cmp = compare_hashes(query_hash, cand_hash)

                emb_sim: Optional[float] = None
                if photo.embedding is not None:
                    emb_sim = round(cosine_similarity(query_emb_res.embedding, photo.embedding), 4)
                elif photo.image_source is not None:
                    cand_emb_res = self.embedding_extractor.extract(photo.image_source)
                    if cand_emb_res.status == "OK" and cand_emb_res.embedding is not None:
                        emb_sim = round(
                            cosine_similarity(query_emb_res.embedding, cand_emb_res.embedding),
                            4,
                        )

                siam_sim: Optional[float] = None
                siam_status = "MODEL_NOT_TRAINED"
                if self.siamese_predictor.is_trained and photo.image_source is not None:
                    pred: SiamesePrediction = self.siamese_predictor.predict_pair(
                        report.image_source, photo.image_source
                    )
                    siam_sim = pred.similarity_score
                    siam_status = pred.status

                primary_vis = siam_sim if siam_sim is not None else (emb_sim if emb_sim is not None else -1.0)
                rank_key = (int(h_cmp.exact_match), int(h_cmp.near_duplicate), primary_vis)
                if rank_key > best_rank_key:
                    best_rank_key = rank_key
                    best_photo_id = photo.photo_id
                    best_exact = h_cmp.exact_match
                    best_near = h_cmp.near_duplicate
                    best_phash_dist = h_cmp.hamming_distance
                    best_emb_sim = emb_sim
                    best_siam_sim = siam_sim
                    best_siam_status = siam_status

            evidences.append(
                CandidateEvidence(
                    incident_id=inc.incident_id,
                    incident_status=status_enum,
                    is_active=status_enum in ACTIVE_STATUSES,
                    matched_photo_id=best_photo_id,
                    exact_hash_match=best_exact,
                    near_hash_match=best_near,
                    phash_distance=best_phash_dist,
                    embedding_similarity=best_emb_sim,
                    siamese_similarity=best_siam_sim,
                    siamese_status=best_siam_status,
                    gps_result=gps_res,
                    time_result=time_res,
                )
            )

        evidences.sort(
            key=lambda e: (
                int(e.exact_hash_match),
                int(e.near_hash_match),
                e.siamese_similarity if e.siamese_similarity is not None else -1.0,
                e.embedding_similarity if e.embedding_similarity is not None else -1.0,
                int(e.gps_result.within_radius),
            ),
            reverse=True,
        )
        return "OK", evidences
