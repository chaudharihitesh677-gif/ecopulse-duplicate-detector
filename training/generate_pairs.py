"""Incident-level dataset splitter and positive/negative pair generator.

Prevents data leakage by splitting physical incident folders into train,
validation, and test sets BEFORE generating image pairs. No photograph from
a training incident ever appears in validation or test splits.

Expected folder layout:
    dataset/images/
        incident_001/
            photo_01.jpg
            photo_02.jpg
        incident_002/
            photo_01.jpg
            photo_02.jpg
"""

from __future__ import annotations

import argparse
import csv
import itertools
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image, UnidentifiedImageError

from config import settings


CSV_HEADERS = ["image_a", "image_b", "label", "incident_a", "incident_b", "split"]


@dataclass(frozen=True)
class DatasetSummary:
    total_incidents: int
    total_valid_images: int
    skipped_corrupted: int
    split_incident_counts: Dict[str, int]
    split_pair_counts: Dict[str, Tuple[int, int]]  # (positives, negatives)


def scan_incidents(images_dir: Path) -> Tuple[Dict[str, List[Path]], int]:
    """Scan incident subdirectories and return valid image paths per incident."""
    incidents: Dict[str, List[Path]] = {}
    skipped = 0

    if not images_dir.is_dir():
        return incidents, skipped

    for folder in sorted(images_dir.iterdir()):
        if not folder.is_dir():
            continue
        valid_files: List[Path] = []
        for file_path in sorted(folder.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in settings.allowed_image_extensions:
                continue
            try:
                with Image.open(file_path) as img:
                    img.verify()
                valid_files.append(file_path)
            except (UnidentifiedImageError, OSError, ValueError):
                skipped += 1
        if valid_files:
            incidents[folder.name] = valid_files

    return incidents, skipped


def split_incidents(
    incident_ids: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Split incident IDs into disjoint train, validation, and test lists."""
    ids = list(incident_ids)
    if len(ids) < 3:
        raise ValueError(
            f"At least 3 distinct incident folders are required to split cleanly "
            f"into train/validation/test (found {len(ids)})."
        )

    rng = random.Random(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_ids = ids[:n_train]
    val_ids = ids[n_train : n_train + n_val]
    test_ids = ids[n_train + n_val :]

    return {"train": train_ids, "validation": val_ids, "test": test_ids}


def build_pairs_for_split(
    split_name: str,
    split_ids: Sequence[str],
    incidents: Dict[str, List[Path]],
    base_dir: Path,
    neg_to_pos_ratio: float = 1.0,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], int, int]:
    """Generate positive (same incident) and negative (different incident) pairs."""
    rng = random.Random(f"{seed}:{split_name}")
    positives: List[Dict[str, str]] = []

    for inc_id in split_ids:
        photos = incidents[inc_id]
        for img_a, img_b in itertools.combinations(photos, 2):
            positives.append(
                {
                    "image_a": str(img_a.relative_to(base_dir).as_posix()),
                    "image_b": str(img_b.relative_to(base_dir).as_posix()),
                    "label": "1",
                    "incident_a": inc_id,
                    "incident_b": inc_id,
                    "split": split_name,
                }
            )

    all_neg_candidates: List[Tuple[str, Path, str, Path]] = []
    for inc_a, inc_b in itertools.combinations(split_ids, 2):
        for img_a in incidents[inc_a]:
            for img_b in incidents[inc_b]:
                all_neg_candidates.append((inc_a, img_a, inc_b, img_b))

    target_neg = max(len(positives), 1)
    target_neg = int(round(target_neg * neg_to_pos_ratio))
    rng.shuffle(all_neg_candidates)
    selected_neg = all_neg_candidates[: min(target_neg, len(all_neg_candidates))]

    negatives: List[Dict[str, str]] = [
        {
            "image_a": str(img_a.relative_to(base_dir).as_posix()),
            "image_b": str(img_b.relative_to(base_dir).as_posix()),
            "label": "0",
            "incident_a": inc_a,
            "incident_b": inc_b,
            "split": split_name,
        }
        for inc_a, img_a, inc_b, img_b in selected_neg
    ]

    rows = positives + negatives
    rng.shuffle(rows)
    return rows, len(positives), len(negatives)


def generate_pair_csvs(
    images_dir: Path,
    output_dir: Path,
    base_dir: Path | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    neg_to_pos_ratio: float = 1.0,
    seed: int = 42,
) -> DatasetSummary:
    """Create train.csv, validation.csv, and test.csv with zero incident leakage."""
    resolved_base = base_dir or images_dir.parent.parent
    incidents, skipped = scan_incidents(images_dir)
    if not incidents:
        raise FileNotFoundError(
            f"No valid incident image folders found in '{images_dir}'. "
            "Organize real photos as dataset/images/incident_001/photo_01.jpg first."
        )

    splits = split_incidents(
        list(incidents.keys()),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    pair_counts: Dict[str, Tuple[int, int]] = {}

    for split_name, inc_ids in splits.items():
        rows, n_pos, n_neg = build_pairs_for_split(
            split_name=split_name,
            split_ids=inc_ids,
            incidents=incidents,
            base_dir=resolved_base,
            neg_to_pos_ratio=neg_to_pos_ratio,
            seed=seed,
        )
        csv_path = output_dir / f"{split_name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_HEADERS)
            writer.writeheader()
            writer.writerows(rows)
        pair_counts[split_name] = (n_pos, n_neg)

    return DatasetSummary(
        total_incidents=len(incidents),
        total_valid_images=sum(len(v) for v in incidents.values()),
        skipped_corrupted=skipped,
        split_incident_counts={k: len(v) for k, v in splits.items()},
        split_pair_counts=pair_counts,
    )


def verify_no_leakage(train_csv: Path, val_csv: Path, test_csv: Path) -> Tuple[bool, Dict[str, set[str]]]:
    """Verify that zero physical incident IDs overlap across train, val, and test CSVs."""
    split_sets: Dict[str, set[str]] = {}
    for name, path in [("train", train_csv), ("validation", val_csv), ("test", test_csv)]:
        inc_set: set[str] = set()
        with path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                inc_set.add(row["incident_a"])
                inc_set.add(row["incident_b"])
        split_sets[name] = inc_set

    overlap_tv = split_sets["train"] & split_sets["validation"]
    overlap_tt = split_sets["train"] & split_sets["test"]
    overlap_vt = split_sets["validation"] & split_sets["test"]
    is_clean = not (overlap_tv or overlap_tt or overlap_vt)
    return is_clean, {
        "train_val_overlap": overlap_tv,
        "train_test_overlap": overlap_tt,
        "val_test_overlap": overlap_vt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate leakage-free Siamese image pairs.")
    parser.add_argument("--images-dir", type=Path, default=Path("dataset/images"))
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/pairs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = generate_pair_csvs(args.images_dir, args.output_dir, seed=args.seed)
    print(f"Incidents scanned: {summary.total_incidents} ({summary.total_valid_images} valid photos)")
    if summary.skipped_corrupted:
        print(f"Skipped corrupted files: {summary.skipped_corrupted}")
    for split_name, (n_pos, n_neg) in summary.split_pair_counts.items():
        print(f"  {split_name}: {summary.split_incident_counts[split_name]} incidents | {n_pos} positive, {n_neg} negative pairs")

    clean, overlaps = verify_no_leakage(
        args.output_dir / "train.csv",
        args.output_dir / "validation.csv",
        args.output_dir / "test.csv",
    )
    print(f"Leakage check passed: {clean} (overlaps={overlaps})")


if __name__ == "__main__":
    main()
