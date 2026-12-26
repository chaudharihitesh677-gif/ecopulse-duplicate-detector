"""Final Duplicate Incident Decision Engine for EcoPulse AI.

Combines all five modules (Image Embeddings, Siamese Network, GPS Matching,
Time Matching, Incident Matching) plus SHA-256 / pHash pre-checks into a safe,
auditable decision:
- NEW_INCIDENT
- DUPLICATE_INCIDENT
- POSSIBLE_DUPLICATE
- MANUAL_REVIEW

Prioritizes preventing false duplicate merges and uses MANUAL_REVIEW as a safe
fallback whenever evidence is conflicting, incomplete, or involves a resolved
incident.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Sequence

from detector.incident_matcher import (
    CandidateEvidence,
    CandidateIncident,
    IncidentMatcher,
    NewReportInput,
)


class Decision(str, Enum):
    NEW_INCIDENT = "NEW_INCIDENT"
    DUPLICATE_INCIDENT = "DUPLICATE_INCIDENT"
    POSSIBLE_DUPLICATE = "POSSIBLE_DUPLICATE"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class RecommendedAction(str, Enum):
    CREATE_NEW_INCIDENT = "CREATE_NEW_INCIDENT"
    LINK_REPORT_TO_EXISTING_INCIDENT = "LINK_REPORT_TO_EXISTING_INCIDENT"
    FLAG_FOR_MANUAL_REVIEW = "FLAG_FOR_MANUAL_REVIEW"
    REVIEW_FOR_REOPEN_OR_NEW_INCIDENT = "REVIEW_FOR_REOPEN_OR_NEW_INCIDENT"


@dataclass(frozen=True)
class DecisionThresholds:
    """Configurable thresholds (provisional defaults — calibrate on validation set before pilot)."""

    strong_visual_similarity: float = 0.85
    moderate_visual_similarity: float = 0.65
    siamese_strong_similarity: float = 0.80
    siamese_moderate_similarity: float = 0.60


@dataclass(frozen=True)
class DuplicateDecisionResult:
    decision: Decision
    matched_incident_id: Optional[str]
    visual_similarity: Optional[float]
    siamese_similarity: Optional[float]
    siamese_status: str
    hash_match: str  # "EXACT_SHA256", "NEAR_PHASH", "NONE"
    gps_distance_meters: Optional[float]
    gps_status: Optional[str]
    time_difference_minutes: Optional[float]
    time_status: Optional[str]
    incident_status: Optional[str]
    reason: str
    recommended_action: RecommendedAction

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision.value,
            "matched_incident_id": self.matched_incident_id,
            "visual_similarity": self.visual_similarity,
            "siamese_similarity": self.siamese_similarity,
            "siamese_status": self.siamese_status,
            "hash_match": self.hash_match,
            "gps_distance_meters": self.gps_distance_meters,
            "gps_status": self.gps_status,
            "time_difference_minutes": self.time_difference_minutes,
            "time_status": self.time_status,
            "incident_status": self.incident_status,
            "reason": self.reason,
            "recommended_action": self.recommended_action.value,
        }


class DuplicateDecisionEngine:
    """Evaluates candidate evidence and produces a structured municipal decision."""

    def __init__(
        self,
        matcher: Optional[IncidentMatcher] = None,
        thresholds: Optional[DecisionThresholds] = None,
    ) -> None:
        self.matcher = matcher or IncidentMatcher()
        self.thresholds = thresholds or DecisionThresholds()

    def _classify_visual_strength(self, ev: CandidateEvidence) -> str:
        """Return 'STRONG', 'MODERATE', or 'WEAK' based on available visual evidence."""
        if ev.exact_hash_match or ev.near_hash_match:
            return "STRONG"

        if ev.siamese_similarity is not None:
            if ev.siamese_similarity >= self.thresholds.siamese_strong_similarity:
                return "STRONG"
            if ev.siamese_similarity >= self.thresholds.siamese_moderate_similarity:
                return "MODERATE"
            return "WEAK"

        if ev.embedding_similarity is not None:
            if ev.embedding_similarity >= self.thresholds.strong_visual_similarity:
                return "STRONG"
            if ev.embedding_similarity >= self.thresholds.moderate_visual_similarity:
                return "MODERATE"
        return "WEAK"

    @staticmethod
    def _hash_label(ev: CandidateEvidence) -> str:
        if ev.exact_hash_match:
            return "EXACT_SHA256"
        if ev.near_hash_match:
            return "NEAR_PHASH"
        return "NONE"

    def decide(
        self,
        report: NewReportInput,
        candidates: Sequence[CandidateIncident],
    ) -> DuplicateDecisionResult:
        query_status, evidences = self.matcher.evaluate_candidates(report, candidates)
        if query_status != "OK":
            raise ValueError(f"Invalid report image: {query_status}")

        if not evidences:
            return DuplicateDecisionResult(
                decision=Decision.NEW_INCIDENT,
                matched_incident_id=None,
                visual_similarity=None,
                siamese_similarity=None,
                siamese_status=(
                    "MODEL_NOT_TRAINED" if not self.matcher.siamese_predictor.is_trained else "NOT_RUN"
                ),
                hash_match="NONE",
                gps_distance_meters=None,
                gps_status=None,
                time_difference_minutes=None,
                time_status=None,
                incident_status=None,
                reason="No existing candidate incidents found.",
                recommended_action=RecommendedAction.CREATE_NEW_INCIDENT,
            )

        best = evidences[0]
        visual_strength = self._classify_visual_strength(best)
        hash_label = self._hash_label(best)
        gps_ok = best.gps_result.within_radius
        gps_missing = best.gps_result.status in {"MISSING_COORDINATES", "INVALID_COORDINATES"}
        gps_conflict = best.gps_result.status == "FAR"
        time_ok = best.time_result.within_window

        # Rule 1: Weak visual evidence -> never auto-merge (even if GPS and time are very close)
        if visual_strength == "WEAK":
            return DuplicateDecisionResult(
                decision=Decision.NEW_INCIDENT,
                matched_incident_id=None,
                visual_similarity=best.embedding_similarity,
                siamese_similarity=best.siamese_similarity,
                siamese_status=best.siamese_status,
                hash_match=hash_label,
                gps_distance_meters=best.gps_result.distance_meters,
                gps_status=best.gps_result.status,
                time_difference_minutes=best.time_result.time_difference_minutes,
                time_status=best.time_result.status,
                incident_status=best.incident_status.value,
                reason="Visual evidence does not match existing candidate incidents; GPS/time proximity alone cannot merge.",
                recommended_action=RecommendedAction.CREATE_NEW_INCIDENT,
            )

        # Rule 2: Resolved or closed incident -> never auto-merge; route to reopen/new review
        if not best.is_active:
            return DuplicateDecisionResult(
                decision=Decision.MANUAL_REVIEW,
                matched_incident_id=best.incident_id,
                visual_similarity=best.embedding_similarity,
                siamese_similarity=best.siamese_similarity,
                siamese_status=best.siamese_status,
                hash_match=hash_label,
                gps_distance_meters=best.gps_result.distance_meters,
                gps_status=best.gps_result.status,
                time_difference_minutes=best.time_result.time_difference_minutes,
                time_status=best.time_result.status,
                incident_status=best.incident_status.value,
                reason=(
                    f"Matched incident {best.incident_id} is {best.incident_status.value}. "
                    "Do not auto-merge; review whether this is recurring waste, a reopen, or a new incident."
                ),
                recommended_action=RecommendedAction.REVIEW_FOR_REOPEN_OR_NEW_INCIDENT,
            )

        # Rule 3: Strong visual evidence on an active incident
        if visual_strength == "STRONG":
            if gps_ok and time_ok:
                return DuplicateDecisionResult(
                    decision=Decision.DUPLICATE_INCIDENT,
                    matched_incident_id=best.incident_id,
                    visual_similarity=best.embedding_similarity,
                    siamese_similarity=best.siamese_similarity,
                    siamese_status=best.siamese_status,
                    hash_match=hash_label,
                    gps_distance_meters=best.gps_result.distance_meters,
                    gps_status=best.gps_result.status,
                    time_difference_minutes=best.time_result.time_difference_minutes,
                    time_status=best.time_result.status,
                    incident_status=best.incident_status.value,
                    reason=(
                        f"Strong visual evidence ({hash_label if hash_label != 'NONE' else 'visual match'}) "
                        f"aligned with nearby GPS ({best.gps_result.distance_meters} m) and active incident {best.incident_id}."
                    ),
                    recommended_action=RecommendedAction.LINK_REPORT_TO_EXISTING_INCIDENT,
                )

            if gps_conflict:
                return DuplicateDecisionResult(
                    decision=Decision.MANUAL_REVIEW,
                    matched_incident_id=best.incident_id,
                    visual_similarity=best.embedding_similarity,
                    siamese_similarity=best.siamese_similarity,
                    siamese_status=best.siamese_status,
                    hash_match=hash_label,
                    gps_distance_meters=best.gps_result.distance_meters,
                    gps_status=best.gps_result.status,
                    time_difference_minutes=best.time_result.time_difference_minutes,
                    time_status=best.time_result.status,
                    incident_status=best.incident_status.value,
                    reason=(
                        f"Strong visual match with {best.incident_id}, but GPS coordinates conflict "
                        f"({best.gps_result.distance_meters} m apart). Routed to manual review."
                    ),
                    recommended_action=RecommendedAction.FLAG_FOR_MANUAL_REVIEW,
                )

            if gps_missing:
                return DuplicateDecisionResult(
                    decision=Decision.MANUAL_REVIEW,
                    matched_incident_id=best.incident_id,
                    visual_similarity=best.embedding_similarity,
                    siamese_similarity=best.siamese_similarity,
                    siamese_status=best.siamese_status,
                    hash_match=hash_label,
                    gps_distance_meters=None,
                    gps_status=best.gps_result.status,
                    time_difference_minutes=best.time_result.time_difference_minutes,
                    time_status=best.time_result.status,
                    incident_status=best.incident_status.value,
                    reason=(
                        f"Strong visual match with active incident {best.incident_id}, "
                        "but GPS coordinates are missing. Routed to manual review for safe confirmation."
                    ),
                    recommended_action=RecommendedAction.FLAG_FOR_MANUAL_REVIEW,
                )

            # Borderline GPS or outside time window with strong visual match
            return DuplicateDecisionResult(
                decision=Decision.POSSIBLE_DUPLICATE,
                matched_incident_id=best.incident_id,
                visual_similarity=best.embedding_similarity,
                siamese_similarity=best.siamese_similarity,
                siamese_status=best.siamese_status,
                hash_match=hash_label,
                gps_distance_meters=best.gps_result.distance_meters,
                gps_status=best.gps_result.status,
                time_difference_minutes=best.time_result.time_difference_minutes,
                time_status=best.time_result.status,
                incident_status=best.incident_status.value,
                reason=(
                    f"Strong visual match with active incident {best.incident_id}, "
                    "but GPS or time window is borderline. Verify before linking."
                ),
                recommended_action=RecommendedAction.FLAG_FOR_MANUAL_REVIEW,
            )

        # Rule 4: Moderate / uncertain visual evidence -> safe MANUAL_REVIEW
        return DuplicateDecisionResult(
            decision=Decision.MANUAL_REVIEW,
            matched_incident_id=best.incident_id,
            visual_similarity=best.embedding_similarity,
            siamese_similarity=best.siamese_similarity,
            siamese_status=best.siamese_status,
            hash_match=hash_label,
            gps_distance_meters=best.gps_result.distance_meters,
            gps_status=best.gps_result.status,
            time_difference_minutes=best.time_result.time_difference_minutes,
            time_status=best.time_result.status,
            incident_status=best.incident_status.value,
            reason=(
                f"Uncertain visual similarity with active incident {best.incident_id}. "
                "Routed to manual review to prevent accidental duplicate merging."
            ),
            recommended_action=RecommendedAction.FLAG_FOR_MANUAL_REVIEW,
        )
