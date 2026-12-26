"""Dataset validation tool for EcoPulse AI real waste dataset.

Checks:
1. Missing image files referenced in metadata/images.csv
2. Invalid image formats (unsupported file extensions)
3. Corrupted images (unreadable by Pillow)
4. Duplicate SHA-256 hashes across images
5. Duplicate image_id entries in metadata/images.csv
6. Missing incident_id entries in metadata/images.csv
7. Missing metadata (images on disk not listed in images.csv)
8. Incorrect folder organization (loose files in dataset/images/ or folder/incident mismatch)
9. Incorrect CSV paths (absolute paths or paths outside dataset/images/)
10. Unverified labels (verified_label != VERIFIED)
11. Incident folders with insufficient valid photographs (< min_photos_per_incident)

Writes reports to dataset/reports/validation_report.json and validation_report.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Set

from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VERIFIED_VALUES = {"VERIFIED", "TRUE", "YES", "1"}


@dataclass
class ValidationReport:
    dataset_root: str
    total_metadata_rows: int = 0
    total_valid_images_on_disk: int = 0
    total_incident_folders: int = 0
    verified_label_count: int = 0
    unverified_label_count: int = 0
    missing_files: List[str] = field(default_factory=list)
    invalid_formats: List[str] = field(default_factory=list)
    corrupted_images: List[str] = field(default_factory=list)
    duplicate_sha256: Dict[str, List[str]] = field(default_factory=dict)
    duplicate_image_ids: List[str] = field(default_factory=list)
    missing_incident_ids: List[str] = field(default_factory=list)
    untracked_images_missing_metadata: List[str] = field(default_factory=list)
    incorrect_folder_organization: List[str] = field(default_factory=list)
    incorrect_csv_paths: List[str] = field(default_factory=list)
    unverified_image_ids: List[str] = field(default_factory=list)
    insufficient_photo_incidents: Dict[str, int] = field(default_factory=dict)
    ready_for_training: bool = False


def is_verified_label(value: str) -> bool:
    return (value or "").strip().upper() in VERIFIED_VALUES


def resolve_image_path(dataset_root: Path, raw_path: str) -> tuple[Path | None, bool]:
    """Return (resolved_path, is_valid_relative_csv_path)."""
    cleaned = (raw_path or "").strip().replace("\\", "/")
    if not cleaned:
        return None, False
    p = Path(cleaned)
    if p.is_absolute():
        return None, False
    if cleaned.startswith("dataset/images/"):
        rel = cleaned[len("dataset/") :]
        return dataset_root / rel, True
    if cleaned.startswith("images/"):
        return dataset_root / cleaned, True
    return None, False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dataset(
    dataset_root: Path = Path("dataset"),
    min_photos_per_incident: int = 2,
    write_reports: bool = True,
) -> ValidationReport:
    dataset_root = Path(dataset_root)
    images_dir = dataset_root / "images"
    metadata_csv = dataset_root / "metadata" / "images.csv"
    reports_dir = dataset_root / "reports"

    report = ValidationReport(dataset_root=str(dataset_root))
    sha_to_paths: Dict[str, List[str]] = defaultdict(list)
    valid_disk_files: Set[Path] = set()
    incident_valid_counts: Dict[str, int] = defaultdict(int)

    # 1. Inspect disk layout inside dataset/images/
    if images_dir.is_dir():
        for entry in sorted(images_dir.iterdir()):
            if entry.name == ".gitkeep":
                continue
            if entry.is_file():
                report.incorrect_folder_organization.append(
                    f"Loose file directly in dataset/images/: {entry.name}"
                )
                continue
            if entry.is_dir():
                report.total_incident_folders += 1
                inc_name = entry.name
                incident_valid_counts.setdefault(inc_name, 0)
                for file_path in sorted(entry.iterdir()):
                    if not file_path.is_file() or file_path.name == ".gitkeep":
                        continue
                    rel_display = f"images/{inc_name}/{file_path.name}"
                    if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
                        report.invalid_formats.append(rel_display)
                        continue
                    try:
                        with Image.open(file_path) as img:
                            img.verify()
                    except (UnidentifiedImageError, OSError, ValueError):
                        report.corrupted_images.append(rel_display)
                        continue
                    valid_disk_files.add(file_path.resolve())
                    incident_valid_counts[inc_name] += 1
                    sha_to_paths[_sha256_file(file_path)].append(rel_display)

    report.total_valid_images_on_disk = len(valid_disk_files)

    for digest, paths in sha_to_paths.items():
        if len(paths) > 1:
            report.duplicate_sha256[digest] = paths

    for inc_name, cnt in sorted(incident_valid_counts.items()):
        if cnt < min_photos_per_incident:
            report.insufficient_photo_incidents[inc_name] = cnt

    # 2. Validate metadata/images.csv
    tracked_disk_files: Set[Path] = set()
    seen_image_ids: Set[str] = set()

    if metadata_csv.is_file():
        with metadata_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=2):
                report.total_metadata_rows += 1
                img_id = (row.get("image_id") or "").strip()
                inc_id = (row.get("incident_id") or "").strip()
                raw_path = (row.get("image_path") or "").strip()
                verified_raw = (row.get("verified_label") or "").strip()

                if not img_id:
                    report.duplicate_image_ids.append(f"Row {idx}: blank image_id")
                elif img_id in seen_image_ids:
                    report.duplicate_image_ids.append(img_id)
                else:
                    seen_image_ids.add(img_id)

                if not inc_id:
                    report.missing_incident_ids.append(img_id or f"Row {idx}")

                if is_verified_label(verified_raw):
                    report.verified_label_count += 1
                else:
                    report.unverified_label_count += 1
                    report.unverified_image_ids.append(img_id or f"Row {idx}")

                resolved, path_ok = resolve_image_path(dataset_root, raw_path)
                if not path_ok or resolved is None:
                    report.incorrect_csv_paths.append(f"{img_id or f'Row {idx}'}: '{raw_path}'")
                    continue

                if not resolved.is_file():
                    report.missing_files.append(raw_path)
                    continue

                tracked_disk_files.add(resolved.resolve())
                if inc_id and resolved.parent.name != inc_id:
                    report.incorrect_folder_organization.append(
                        f"{img_id}: folder '{resolved.parent.name}' does not match incident_id '{inc_id}'"
                    )

    # 3. Detect images on disk missing from images.csv
    for disk_file in sorted(valid_disk_files - tracked_disk_files):
        try:
            rel = disk_file.relative_to(dataset_root.resolve()).as_posix()
        except ValueError:
            rel = str(disk_file)
        report.untracked_images_missing_metadata.append(rel)

    # 4. Determine training readiness (requires >=3 incidents with >=2 verified valid photos & zero critical errors)
    has_critical_errors = any(
        [
            report.missing_files,
            report.invalid_formats,
            report.corrupted_images,
            report.duplicate_sha256,
            report.duplicate_image_ids,
            report.missing_incident_ids,
            report.incorrect_folder_organization,
            report.incorrect_csv_paths,
        ]
    )
    sufficient_incidents = sum(
        1 for cnt in incident_valid_counts.values() if cnt >= min_photos_per_incident
    )
    report.ready_for_training = (
        not has_critical_errors
        and sufficient_incidents >= 3
        and report.verified_label_count >= 6
    )

    if write_reports:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "validation_report.json").write_text(
            json.dumps(asdict(report), indent=2), encoding="utf-8"
        )
        md_lines = [
            "# EcoPulse Dataset Validation Report",
            "",
            f"- **Valid images actually on disk:** {report.total_valid_images_on_disk}",
            f"- **Incident folders:** {report.total_incident_folders}",
            f"- **Metadata rows (`images.csv`):** {report.total_metadata_rows}",
            f"- **Verified labels:** {report.verified_label_count}",
            f"- **Unverified labels:** {report.unverified_label_count}",
            f"- **Missing files:** {len(report.missing_files)}",
            f"- **Invalid formats:** {len(report.invalid_formats)}",
            f"- **Corrupted images:** {len(report.corrupted_images)}",
            f"- **Duplicate SHA-256 groups:** {len(report.duplicate_sha256)}",
            f"- **Duplicate image IDs:** {len(report.duplicate_image_ids)}",
            f"- **Missing incident IDs:** {len(report.missing_incident_ids)}",
            f"- **Untracked images (missing metadata):** {len(report.untracked_images_missing_metadata)}",
            f"- **Folder organization issues:** {len(report.incorrect_folder_organization)}",
            f"- **Incorrect CSV paths:** {len(report.incorrect_csv_paths)}",
            f"- **Incidents with < {min_photos_per_incident} photos:** {len(report.insufficient_photo_incidents)}",
            f"- **Ready for Siamese training:** {'YES' if report.ready_for_training else 'NO'}",
        ]
        (reports_dir / "validation_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate EcoPulse real waste dataset.")
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--min-photos", type=int, default=2)
    args = parser.parse_args()

    rep = validate_dataset(args.dataset_root, min_photos_per_incident=args.min_photos)
    print(f"Valid images on disk : {rep.total_valid_images_on_disk}")
    print(f"Incident folders     : {rep.total_incident_folders}")
    print(f"Verified / Unverified: {rep.verified_label_count} / {rep.unverified_label_count}")
    print(f"Missing / Corrupted  : {len(rep.missing_files)} / {len(rep.corrupted_images)}")
    print(f"Duplicate SHA-256    : {len(rep.duplicate_sha256)}")
    print(f"Ready for training   : {rep.ready_for_training}")
    print(f"Report written to    : {args.dataset_root / 'reports' / 'validation_report.md'}")


if __name__ == "__main__":
    main()
