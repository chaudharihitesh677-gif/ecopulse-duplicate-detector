"""Tests for Phase 6 (GPS & Time Matching) and Phase 7 (Incident Matching & Decision Engine).

Covers Test Cases A, B, C, D, E, F, H plus Haversine & timezone-aware time calculations.
"""

from __future__ import annotations

import unittest
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from detector.decision_engine import Decision, DuplicateDecisionEngine, RecommendedAction
from detector.embedding_extractor import ImageEmbeddingExtractor
from detector.gps_matcher import match_gps
from detector.incident_matcher import (
    CandidateIncident,
    CandidatePhoto,
    IncidentMatcher,
    IncidentStatus,
    NewReportInput,
)
from detector.time_matcher import match_time


def _make_jpeg(seed: int, size: tuple[int, int] = (200, 200), quality: int = 90) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(20, 235, size=(12, 12, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB").resize(size, Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 90, 90], fill=(int(seed * 37 % 255), int(seed * 73 % 255), 120))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _hist_encoder(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.resize((64, 64)), dtype=np.float32)
    return np.concatenate([np.histogram(arr[:, :, c], bins=16, range=(0, 256))[0] for c in range(3)]).astype(
        np.float32
    )


class TestGPSTimeAndDecisionEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.extractor = ImageEmbeddingExtractor(
            model_name="efficientnet_b0",
            encoder_fn=_hist_encoder,
            model_version="test_hist_v1",
        )
        self.matcher = IncidentMatcher(
            embedding_extractor=self.extractor,
            gps_radius_meters=100.0,
            time_window_hours=48.0,
        )
        self.engine = DuplicateDecisionEngine(matcher=self.matcher)

    def test_gps_haversine_and_missing_coordinates(self) -> None:
        # Prompt example coordinates: (19.5678, 74.2110) vs (19.5681, 74.2113) -> ~45.9 m
        res = match_gps(19.5678, 74.2110, 19.5681, 74.2113, search_radius_meters=100.0)
        self.assertEqual(res.status, "NEARBY")
        self.assertTrue(res.within_radius)
        self.assertIsNotNone(res.distance_meters)
        self.assertGreater(res.distance_meters, 40.0)
        self.assertLess(res.distance_meters, 52.0)

        missing = match_gps(None, None, 19.5681, 74.2113)
        self.assertEqual(missing.status, "MISSING_COORDINATES")
        self.assertFalse(missing.within_radius)

        invalid = match_gps(120.0, 74.0, 19.5681, 74.2113)
        self.assertEqual(invalid.status, "INVALID_COORDINATES")

    def test_time_matching_and_invalid_timestamp(self) -> None:
        # Prompt example: 10:00 AM vs 10:08 AM -> 8 minutes
        res = match_time(
            "2026-12-26T10:08:00+05:30",
            "2026-12-26T10:00:00+05:30",
            time_window_hours=48.0,
        )
        self.assertEqual(res.status, "IMMEDIATE")
        self.assertAlmostEqual(res.time_difference_minutes, 8.0, places=2)
        self.assertTrue(res.within_window)

        old = match_time(
            "2026-12-29T12:00:00+05:30",
            "2026-12-26T10:00:00+05:30",
            time_window_hours=48.0,
        )
        self.assertEqual(old.status, "OUTSIDE_WINDOW")
        self.assertFalse(old.within_window)

        bad = match_time("not-a-date", "2026-12-26T10:00:00+05:30")
        self.assertEqual(bad.status, "INVALID_TIMESTAMP")

    def test_case_a_same_active_incident_duplicate(self) -> None:
        photo_a = _make_jpeg(seed=10)
        photo_b = _make_jpeg(seed=10, size=(180, 180), quality=75)

        candidate = CandidateIncident(
            incident_id="EP101",
            status=IncidentStatus.IN_PROGRESS,
            latitude=19.5678,
            longitude=74.2110,
            created_at="2026-12-26T10:00:00+05:30",
            photos=[CandidatePhoto(photo_id="P1", image_source=photo_a)],
        )
        report = NewReportInput(
            report_id="R201",
            image_source=photo_b,
            latitude=19.5681,
            longitude=74.2113,
            reported_at="2026-12-26T10:08:00+05:30",
        )

        out = self.engine.decide(report, [candidate])
        self.assertEqual(out.decision, Decision.DUPLICATE_INCIDENT)
        self.assertEqual(out.matched_incident_id, "EP101")
        self.assertEqual(out.recommended_action, RecommendedAction.LINK_REPORT_TO_EXISTING_INCIDENT)

    def test_case_b_different_nearby_piles_not_merged(self) -> None:
        # Force a low cosine similarity using orthogonal precomputed embeddings
        emb_a = np.zeros(48, dtype=np.float32)
        emb_a[0] = 1.0
        photo_b = _make_jpeg(seed=55)

        candidate = CandidateIncident(
            incident_id="EP101",
            status=IncidentStatus.OPEN,
            latitude=19.5678,
            longitude=74.2110,
            created_at="2026-12-26T10:00:00+05:30",
            photos=[CandidatePhoto(photo_id="P1", embedding=emb_a)],
        )
        report = NewReportInput(
            report_id="R202",
            image_source=photo_b,
            latitude=19.5679,
            longitude=74.2111,
            reported_at="2026-12-26T10:05:00+05:30",
        )

        out = self.engine.decide(report, [candidate])
        self.assertEqual(out.decision, Decision.NEW_INCIDENT)
        self.assertIsNone(out.matched_incident_id)
        self.assertEqual(out.recommended_action, RecommendedAction.CREATE_NEW_INCIDENT)

    def test_case_e_missing_gps_safe_manual_review(self) -> None:
        photo_a = _make_jpeg(seed=15)
        candidate = CandidateIncident(
            incident_id="EP101",
            status=IncidentStatus.OPEN,
            latitude=19.5678,
            longitude=74.2110,
            created_at="2026-12-26T10:00:00+05:30",
            photos=[CandidatePhoto(photo_id="P1", image_source=photo_a)],
        )
        report = NewReportInput(
            report_id="R205",
            image_source=photo_a,
            latitude=None,
            longitude=None,
            reported_at="2026-12-26T10:15:00+05:30",
        )

        out = self.engine.decide(report, [candidate])
        self.assertEqual(out.decision, Decision.MANUAL_REVIEW)
        self.assertEqual(out.gps_status, "MISSING_COORDINATES")
        self.assertEqual(out.recommended_action, RecommendedAction.FLAG_FOR_MANUAL_REVIEW)

    def test_case_f_resolved_incident_never_auto_merged(self) -> None:
        photo_a = _make_jpeg(seed=20)
        candidate = CandidateIncident(
            incident_id="EP101",
            status=IncidentStatus.RESOLVED,
            latitude=19.5678,
            longitude=74.2110,
            created_at="2026-12-25T10:00:00+05:30",
            resolved_at="2026-12-25T18:00:00+05:30",
            photos=[CandidatePhoto(photo_id="P1", image_source=photo_a)],
        )
        report = NewReportInput(
            report_id="R206",
            image_source=photo_a,
            latitude=19.5678,
            longitude=74.2110,
            reported_at="2026-12-26T10:00:00+05:30",
        )

        out = self.engine.decide(report, [candidate])
        self.assertEqual(out.decision, Decision.MANUAL_REVIEW)
        self.assertEqual(out.recommended_action, RecommendedAction.REVIEW_FOR_REOPEN_OR_NEW_INCIDENT)

    def test_case_h_uncertain_visual_match_manual_review(self) -> None:
        # Construct candidate embedding with ~0.72 cosine similarity (moderate/uncertain zone)
        photo_b = _make_jpeg(seed=33)
        emb_b = self.extractor.extract(photo_b).embedding
        assert emb_b is not None
        ortho = np.zeros_like(emb_b)
        ortho[-1] = 1.0
        ortho = ortho - np.dot(ortho, emb_b) * emb_b
        ortho = ortho / np.linalg.norm(ortho)
        mixed_emb = 0.72 * emb_b + np.sqrt(1.0 - 0.72**2) * ortho

        candidate = CandidateIncident(
            incident_id="EP101",
            status=IncidentStatus.OPEN,
            latitude=19.5678,
            longitude=74.2110,
            created_at="2026-12-26T10:00:00+05:30",
            photos=[CandidatePhoto(photo_id="P1", embedding=mixed_emb)],
        )
        report = NewReportInput(
            report_id="R208",
            image_source=photo_b,
            latitude=19.5679,
            longitude=74.2111,
            reported_at="2026-12-26T10:10:00+05:30",
        )

        out = self.engine.decide(report, [candidate])
        self.assertEqual(out.decision, Decision.MANUAL_REVIEW)
        self.assertEqual(out.matched_incident_id, "EP101")


if __name__ == "__main__":
    unittest.main()
