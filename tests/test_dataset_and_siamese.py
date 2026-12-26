"""Tests for Phase 4 (dataset pipeline & leakage prevention) and Phase 5 (Siamese pipeline)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from detector.siamese_predictor import SiamesePredictor
from training.generate_pairs import generate_pair_csvs, verify_no_leakage

try:
    import torch
    from training.siamese_network import ContrastiveLoss, SiameseWasteNet
except ImportError:
    torch = None


def _create_temp_incident_tree(base: Path, num_incidents: int = 6, photos_per_incident: int = 3) -> Path:
    images_dir = base / "dataset" / "images"
    for idx in range(1, num_incidents + 1):
        inc_dir = images_dir / f"incident_{idx:03d}"
        inc_dir.mkdir(parents=True, exist_ok=True)
        for p in range(1, photos_per_incident + 1):
            img = Image.new("RGB", (64, 64), color=(idx * 30 % 255, p * 60 % 255, 100))
            img.save(inc_dir / f"photo_{p:02d}.jpg", format="JPEG")
    return images_dir


class TestDatasetAndSiamesePipeline(unittest.TestCase):
    def test_incident_split_prevents_data_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            images_dir = _create_temp_incident_tree(base, num_incidents=6, photos_per_incident=3)
            out_dir = base / "dataset" / "pairs"

            summary = generate_pair_csvs(images_dir, out_dir, base_dir=base, seed=42)
            self.assertEqual(summary.total_incidents, 6)
            self.assertEqual(summary.total_valid_images, 18)
            self.assertEqual(summary.skipped_corrupted, 0)

            clean, overlaps = verify_no_leakage(
                out_dir / "train.csv",
                out_dir / "validation.csv",
                out_dir / "test.csv",
            )
            self.assertTrue(clean, f"Detected incident leakage across splits: {overlaps}")

    def test_siamese_predictor_reports_untrained_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            predictor = SiamesePredictor(checkpoint_path=Path(tmp) / "missing.pt")
            self.assertFalse(predictor.is_trained)
            res = predictor.predict_pair(b"dummy_a", b"dummy_b")
            self.assertEqual(res.status, "MODEL_NOT_TRAINED")
            self.assertIsNone(res.similarity_score)
            self.assertIsNone(res.same_incident)

    @unittest.skipIf(torch is None, "PyTorch not installed in this environment")
    def test_siamese_network_forward_and_contrastive_loss(self) -> None:
        model = SiameseWasteNet(backbone_name="efficientnet_b0", embedding_dim=128, pretrained=False)
        model.eval()
        batch_a = torch.randn(2, 3, 224, 224)
        batch_b = torch.randn(2, 3, 224, 224)
        labels = torch.tensor([1.0, 0.0])

        emb_a, emb_b = model(batch_a, batch_b)
        self.assertEqual(tuple(emb_a.shape), (2, 128))
        self.assertEqual(tuple(emb_b.shape), (2, 128))

        norms = torch.linalg.norm(emb_a, dim=1)
        self.assertTrue(np.allclose(norms.detach().numpy(), np.ones(2), atol=1e-4))

        loss = ContrastiveLoss(margin=1.0)(emb_a, emb_b, labels)
        self.assertGreaterEqual(float(loss.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
