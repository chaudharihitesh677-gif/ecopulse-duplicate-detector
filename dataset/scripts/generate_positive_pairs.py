"""Generate verified positive pairs (label = 1, same physical garbage pile).

Reads ONLY verified rows from dataset/metadata/images.csv whose image files
actually exist and decode cleanly. Splits by incident_id FIRST (70/15/15) so
no physical incident ever leaks across train, validation, and test splits.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image, UnidentifiedImageError

from dataset.scripts.validate_dataset import is_verified_label, resolve_image_path

PAIR_HEADERS = ["image_a", "image_b", "label", "incident_a", "incident_b", "split"]


def load_verified_incident_images(dataset_root: Path) -> Dict[str, List[str]]:
    """Return {incident_id: [relative_image_paths]} for verified, valid, existing photos only."""
    metadata_csv = dataset_root / "metadata" / "images.csv"
    incidents: Dict[str, List[str]] = defaultdict(list)

    if not metadata_csv.is_file():
        return dict(incidents)

    with metadata_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if not is_verified_label(row.get("verified_label") or ""):
                continue
            inc_id = (row.get("incident_id") or "").strip()
            raw_path = (row.get("image_path") or "").strip().replace("\\", "/")
            if not inc_id or not raw_path:
                continue
            resolved, path_ok = resolve_image_path(dataset_root, raw_path)
            if not path_ok or resolved is None or not resolved.is_file():
                continue
            try:
                with Image.open(resolved) as img:
                    img.verify()
            except (UnidentifiedImageError, OSError, ValueError):
                continue
            normalized_path = raw_path if raw_path.startswith("dataset/") else f"dataset/{raw_path}"
            incidents[inc_id].append(normalized_path)

    return {k: sorted(v) for k, v in sorted(incidents.items()) if len(v) >= 2}


def split_incident_ids(
    incident_ids: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Deterministically split incident IDs into disjoint train, validation, and test sets."""
    ids = list(sorted(incident_ids))
    if len(ids) < 3:
        raise ValueError(
            f"Need at least 3 verified incidents with >=2 valid photos each to split "
            f"into train/validation/test without leakage (found {len(ids)})."
        )

    rng = random.Random(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    return {
        "train": sorted(ids[:n_train]),
        "validation": sorted(ids[n_train : n_train + n_val]),
        "test": sorted(ids[n_train + n_val :]),
    }


def generate_positive_pairs(
    dataset_root: Path = Path("dataset"),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], Dict[str, List[str]]]:
    """Generate verified positive pairs and write dataset/pairs/positive_pairs.csv."""
    incidents = load_verified_incident_images(dataset_root)
    splits = split_incident_ids(list(incidents.keys()), train_ratio, val_ratio, seed)

    rows: List[Dict[str, str]] = []
    for split_name, inc_ids in splits.items():
        for inc_id in inc_ids:
            for img_a, img_b in itertools.combinations(incidents[inc_id], 2):
                rows.append(
                    {
                        "image_a": img_a,
                        "image_b": img_b,
                        "label": "1",
                        "incident_a": inc_id,
                        "incident_b": inc_id,
                        "split": split_name,
                    }
                )

    out_path = dataset_root / "pairs" / "positive_pairs.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PAIR_HEADERS)
        writer.writeheader()
        writer.writerows(rows)

    return rows, splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verified positive image pairs (label=1).")
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows, splits = generate_positive_pairs(args.dataset_root, seed=args.seed)
    print(f"Generated {len(rows)} verified positive pairs -> {args.dataset_root / 'pairs' / 'positive_pairs.csv'}")
    for split_name, ids in splits.items():
        print(f"  {split_name}: {len(ids)} incidents")


if __name__ == "__main__":
    main()
