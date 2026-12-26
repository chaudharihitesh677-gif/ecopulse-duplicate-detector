"""Generate honest dataset summary report for EcoPulse AI.

Counts ONLY valid image files actually present on disk—never counts missing
files or blank template rows as photographs. Writes JSON and Markdown reports
to dataset/reports/dataset_summary.{json,md}.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Set

from PIL import Image, UnidentifiedImageError

from dataset.scripts.validate_dataset import ALLOWED_EXTENSIONS, validate_dataset


@dataclass
class DatasetSummaryReport:
    total_photographs_present: int = 0
    total_incident_folders: int = 0
    photographs_per_incident: Dict[str, int] = field(default_factory=dict)
    missing_images: int = 0
    corrupted_images: int = 0
    duplicate_file_groups: int = 0
    verified_labels: int = 0
    unverified_labels: int = 0
    positive_pair_count: int = 0
    negative_pair_count: int = 0
    train_incident_count: int = 0
    validation_incident_count: int = 0
    test_incident_count: int = 0
    ready_for_training: bool = False


def _count_csv_rows(csv_path: Path) -> int:
    if not csv_path.is_file():
        return 0
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        return sum(1 for _ in csv.DictReader(fh))


def _count_split_incidents(csv_path: Path) -> int:
    if not csv_path.is_file():
        return 0
    inc_ids: Set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("incident_a"):
                inc_ids.add(row["incident_a"])
            if row.get("incident_b"):
                inc_ids.add(row["incident_b"])
    return len(inc_ids)


def generate_dataset_report(dataset_root: Path = Path("dataset")) -> DatasetSummaryReport:
    dataset_root = Path(dataset_root)
    val = validate_dataset(dataset_root, write_reports=False)

    per_incident: Dict[str, int] = {}
    images_dir = dataset_root / "images"
    if images_dir.is_dir():
        for folder in sorted(images_dir.iterdir()):
            if not folder.is_dir():
                continue
            valid_count = 0
            for file_path in folder.iterdir():
                if not file_path.is_file() or file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
                    continue
                try:
                    with Image.open(file_path) as img:
                        img.verify()
                    valid_count += 1
                except (UnidentifiedImageError, OSError, ValueError):
                    continue
            per_incident[folder.name] = valid_count

    pairs_dir = dataset_root / "pairs"
    summary = DatasetSummaryReport(
        total_photographs_present=sum(per_incident.values()),
        total_incident_folders=len(per_incident),
        photographs_per_incident=per_incident,
        missing_images=len(val.missing_files),
        corrupted_images=len(val.corrupted_images),
        duplicate_file_groups=len(val.duplicate_sha256),
        verified_labels=val.verified_label_count,
        unverified_labels=val.unverified_label_count,
        positive_pair_count=_count_csv_rows(pairs_dir / "positive_pairs.csv"),
        negative_pair_count=_count_csv_rows(pairs_dir / "negative_pairs.csv"),
        train_incident_count=_count_split_incidents(pairs_dir / "train.csv"),
        validation_incident_count=_count_split_incidents(pairs_dir / "validation.csv"),
        test_incident_count=_count_split_incidents(pairs_dir / "test.csv"),
        ready_for_training=val.ready_for_training,
    )

    reports_dir = dataset_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "dataset_summary.json").write_text(
        json.dumps(asdict(summary), indent=2), encoding="utf-8"
    )

    md_lines = [
        "# EcoPulse Real Waste Dataset — Summary Report",
        "",
        f"- **Total photographs actually present:** {summary.total_photographs_present}",
        f"- **Total incident folders:** {summary.total_incident_folders}",
        f"- **Missing images (referenced in CSV):** {summary.missing_images}",
        f"- **Corrupted images:** {summary.corrupted_images}",
        f"- **Duplicate SHA-256 file groups:** {summary.duplicate_file_groups}",
        f"- **Verified labels:** {summary.verified_labels}",
        f"- **Unverified labels:** {summary.unverified_labels}",
        f"- **Positive pairs (`label=1`):** {summary.positive_pair_count}",
        f"- **Negative pairs (`label=0`):** {summary.negative_pair_count}",
        f"- **Train / Validation / Test incidents:** {summary.train_incident_count} / {summary.validation_incident_count} / {summary.test_incident_count}",
        f"- **Ready for Siamese training:** {'YES' if summary.ready_for_training else 'NO'}",
    ]
    (reports_dir / "dataset_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate honest EcoPulse dataset summary report.")
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    args = parser.parse_args()

    s = generate_dataset_report(args.dataset_root)
    print(f"Photographs actually present : {s.total_photographs_present}")
    print(f"Incident folders             : {s.total_incident_folders}")
    print(f"Verified / Unverified labels : {s.verified_labels} / {s.unverified_labels}")
    print(f"Positive / Negative pairs    : {s.positive_pair_count} / {s.negative_pair_count}")
    print(f"Train / Val / Test incidents : {s.train_incident_count} / {s.validation_incident_count} / {s.test_incident_count}")
    print(f"Ready for training           : {s.ready_for_training}")
    print(f"Summary written to           : {args.dataset_root / 'reports' / 'dataset_summary.md'}")


if __name__ == "__main__":
    main()
