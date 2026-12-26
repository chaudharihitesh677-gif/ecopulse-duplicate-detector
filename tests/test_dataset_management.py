"""Automated tests for dataset validation, pair generation, and reporting using temporary fixtures only."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from dataset.scripts.generate_dataset_report import generate_dataset_report
from dataset.scripts.generate_negative_pairs import generate_negative_pairs_and_splits
from dataset.scripts.generate_positive_pairs import generate_positive_pairs
from dataset.scripts.validate_dataset import validate_dataset


def _build_temp_dataset(root: Path, include_issues: bool = False) -> Path:
    ds = root / "dataset"
    (ds / "images").mkdir(parents=True)
    (ds / "metadata").mkdir(parents=True)
    (ds / "pairs").mkdir(parents=True)
    (ds / "reports").mkdir(parents=True)

    rows = []
    for inc_idx in range(1, 7):
        inc_id = f"incident_{inc_idx:03d}"
        inc_dir = ds / "images" / inc_id
        inc_dir.mkdir(parents=True)
        for p_idx in range(1, 4):
            img_name = f"photo_{p_idx:03d}.jpg"
            img_path = inc_dir / img_name
            # Distinct pixel values so SHA-256 hashes are unique
            img = Image.new("RGB", (64, 64), color=(inc_idx * 35 % 255, p_idx * 70 % 255, (inc_idx + p_idx) * 20 % 255))
            img.save(img_path, format="JPEG")
            rows.append(
                {
                    "image_id": f"IMG_{inc_idx:03d}_{p_idx:03d}",
                    "incident_id": inc_id,
                    "image_path": f"dataset/images/{inc_id}/{img_name}",
                    "capture_angle": "front" if p_idx == 1 else "left_45",
                    "latitude": "",
                    "longitude": "",
                    "captured_at": "",
                    "source": "field_camera",
                    "verified_label": "VERIFIED",
                }
            )

    if include_issues:
        # 1. Missing file referenced in CSV
        rows.append(
            {
                "image_id": "IMG_MISSING",
                "incident_id": "incident_001",
                "image_path": "dataset/images/incident_001/does_not_exist.jpg",
                "capture_angle": "wide",
                "latitude": "",
                "longitude": "",
                "captured_at": "",
                "source": "field_camera",
                "verified_label": "UNVERIFIED",
            }
        )
        # 2. Corrupted image file
        (ds / "images" / "incident_001" / "broken.jpg").write_bytes(b"corrupt-data")
        # 3. Loose file directly in dataset/images/
        (ds / "images" / "stray.jpg").write_bytes(b"not-in-incident-folder")
        # 4. Incident folder with only 1 photo (< 2)
        solo_dir = ds / "images" / "incident_099"
        solo_dir.mkdir()
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(solo_dir / "only_one.jpg", format="JPEG")

    csv_path = ds / "metadata" / "images.csv"
    headers = [
        "image_id",
        "incident_id",
        "image_path",
        "capture_angle",
        "latitude",
        "longitude",
        "captured_at",
        "source",
        "verified_label",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    return ds


class TestDatasetManagementTools(unittest.TestCase):
    def test_clean_dataset_validates_splits_and_reports_without_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = _build_temp_dataset(Path(tmp), include_issues=False)

            val = validate_dataset(ds, write_reports=True)
            self.assertEqual(val.total_valid_images_on_disk, 18)
            self.assertEqual(val.total_incident_folders, 6)
            self.assertEqual(val.verified_label_count, 18)
            self.assertTrue(val.ready_for_training)

            pos_rows, splits = generate_positive_pairs(ds, seed=42)
            neg_rows, split_counts = generate_negative_pairs_and_splits(ds, seed=42)
            self.assertGreater(len(pos_rows), 0)
            self.assertGreater(len(neg_rows), 0)
            self.assertEqual(sum(split_counts.values()), len(pos_rows) + len(neg_rows))

            # Confirm zero incident leakage across train / validation / test
            split_inc_sets = {}
            for name in ("train", "validation", "test"):
                inc_set = set()
                with (ds / "pairs" / f"{name}.csv").open("r", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        inc_set.add(row["incident_a"])
                        inc_set.add(row["incident_b"])
                split_inc_sets[name] = inc_set

            self.assertFalse(split_inc_sets["train"] & split_inc_sets["validation"])
            self.assertFalse(split_inc_sets["train"] & split_inc_sets["test"])
            self.assertFalse(split_inc_sets["validation"] & split_inc_sets["test"])

            summary = generate_dataset_report(ds)
            self.assertEqual(summary.total_photographs_present, 18)
            self.assertEqual(summary.positive_pair_count, len(pos_rows))
            self.assertEqual(summary.negative_pair_count, len(neg_rows))
            self.assertEqual(
                summary.train_incident_count + summary.validation_incident_count + summary.test_incident_count,
                6,
            )

    def test_validator_catches_missing_corrupted_unverified_and_insufficient_incidents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = _build_temp_dataset(Path(tmp), include_issues=True)
            val = validate_dataset(ds, write_reports=True)

            self.assertFalse(val.ready_for_training)
            self.assertEqual(len(val.missing_files), 1)
            self.assertEqual(len(val.corrupted_images), 1)
            self.assertEqual(val.unverified_label_count, 1)
            self.assertIn("incident_099", val.insufficient_photo_incidents)
            self.assertTrue(val.incorrect_folder_organization)

            # Summary must never count missing or corrupted files as photographs
            summary = generate_dataset_report(ds)
            self.assertEqual(summary.total_photographs_present, 19)  # 18 + 1 valid in incident_099
            self.assertEqual(summary.missing_images, 1)
            self.assertEqual(summary.corrupted_images, 1)


if __name__ == "__main__":
    unittest.main()
