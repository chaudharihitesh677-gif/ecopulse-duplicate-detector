"""Phase 8 & 9 automated integration tests for Database Layer and FastAPI endpoints."""

from __future__ import annotations

import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    import fastapi  # noqa: F401
    import httpx  # noqa: F401
    import sqlalchemy  # noqa: F401
    from fastapi.testclient import TestClient

    HAS_API_DEPS = True
except ImportError:
    HAS_API_DEPS = False


def _make_jpeg(seed: int, size: tuple[int, int] = (200, 200)) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 220, size=(12, 12, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB").resize(size, Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(img)
    draw.rectangle([25, 25, 110, 110], fill=(int(seed * 41 % 255), 140, 90))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _hist_encoder(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.resize((64, 64)), dtype=np.float32)
    return np.concatenate([np.histogram(arr[:, :, c], bins=16, range=(0, 256))[0] for c in range(3)]).astype(
        np.float32
    )


@unittest.skipUnless(HAS_API_DEPS, "FastAPI, SQLAlchemy, and httpx are required for API tests")
class TestFastAPIAndDatabase(unittest.TestCase):
    def setUp(self) -> None:
        from api import create_app
        from detector.embedding_extractor import ImageEmbeddingExtractor
        from detector.siamese_predictor import SiamesePredictor

        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        db_url = f"sqlite:///{(base / 'test.db').as_posix()}"
        extractor = ImageEmbeddingExtractor(
            model_name="efficientnet_b0",
            encoder_fn=_hist_encoder,
            model_version="test_hist_v1",
        )
        self.app = create_app(
            database_url=db_url,
            storage_dir=base / "uploads",
            embedding_extractor=extractor,
            siamese_predictor=SiamesePredictor(checkpoint_path=base / 'missing.pt'),
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        if hasattr(self.app.state, "db_engine"):
            self.app.state.db_engine.dispose()
        self._tmp.cleanup()

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["siamese_model_status"], "MODEL_NOT_TRAINED")

    def test_full_duplicate_detection_idempotency_and_linking(self) -> None:
        img_a = _make_jpeg(seed=101)

        r1 = self.client.post(
            "/detect-duplicate",
            files={"image": ("pile_a.jpg", img_a, "image/jpeg")},
            data={
                "report_id": "R100",
                "citizen_id": "CIT_A",
                "latitude": "19.5678",
                "longitude": "74.2110",
                "reported_at": "2026-12-26T10:00:00+05:30",
                "idempotency_key": "wa_msg_001",
            },
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["decision"], "NEW_INCIDENT")

        r1_replay = self.client.post(
            "/detect-duplicate",
            files={"image": ("pile_a.jpg", img_a, "image/jpeg")},
            data={
                "report_id": "R100",
                "citizen_id": "CIT_A",
                "latitude": "19.5678",
                "longitude": "74.2110",
                "reported_at": "2026-12-26T10:00:00+05:30",
                "idempotency_key": "wa_msg_001",
            },
        )
        self.assertEqual(r1_replay.status_code, 200)
        self.assertTrue(r1_replay.json()["idempotent_replay"])

        r2 = self.client.post(
            "/detect-duplicate",
            files={"image": ("pile_b.jpg", img_a, "image/jpeg")},
            data={
                "report_id": "R101",
                "citizen_id": "CIT_B",
                "latitude": "19.5681",
                "longitude": "74.2113",
                "reported_at": "2026-12-26T10:08:00+05:30",
                "idempotency_key": "wa_msg_002",
            },
        )
        self.assertEqual(r2.status_code, 200)
        body2 = r2.json()
        self.assertEqual(body2["decision"], "DUPLICATE_INCIDENT")
        self.assertEqual(body2["matched_incident_id"], "EP_R100")

        inc_resp = self.client.get("/incidents/EP_R100")
        self.assertEqual(inc_resp.status_code, 200)
        inc_data = inc_resp.json()
        report_ids = {r["report_id"] for r in inc_data["reports"]}
        self.assertEqual(report_ids, {"R100", "R101"})

        link_resp = self.client.post(
            "/incidents/EP_R100/link-report",
            json={
                "report_id": "R102",
                "citizen_id": "CIT_C",
                "latitude": 19.5680,
                "longitude": 74.2112,
                "reason": "Officer confirmed same pile during manual review.",
            },
        )
        self.assertEqual(link_resp.status_code, 200)
        self.assertEqual(link_resp.json()["total_linked_reports"], 3)

    def test_corrupted_image_returns_http_400(self) -> None:
        resp = self.client.post(
            "/detect-duplicate",
            files={"image": ("broken.jpg", b"corrupted-bytes", "image/jpeg")},
            data={"report_id": "R_BAD"},
        )
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
