"""Generate verified negative pairs (label = 0) and leakage-free train/val/test CSVs.

Uses the exact same deterministic incident-level split as generate_positive_pairs.py
so no physical incident ever appears in more than one split. Combines positive and
negative pairs into dataset/pairs/train.csv, validation.csv, and test.csv.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import random
from pathlib import Path
from typing import Dict, List, Tuple

from dataset.scripts.generate_positive_pairs import (
    PAIR_HEADERS,
    load_verified_incident_images,
    split_incident_ids,
)


def generate_negative_pairs_and_splits(
    dataset_root: Path = Path("dataset"),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    neg_to_pos_ratio: float = 1.0,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """Generate negative_pairs.csv and combined leakage-free train/validation/test CSVs."""
    incidents = load_verified_incident_images(dataset_root)
    splits = split_incident_ids(list(incidents.keys()), train_ratio, val_ratio, seed)

    pos_path = dataset_root / "pairs" / "positive_pairs.csv"
    pos_by_split: Dict[str, List[Dict[str, str]]] = {"train": [], "validation": [], "test": []}
    if pos_path.is_file():
        with pos_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("split") in pos_by_split:
                    pos_by_split[row["split"]].append(row)

    all_negatives: List[Dict[str, str]] = []
    split_counts: Dict[str, int] = {}

    for split_name, inc_ids in splits.items():
        rng = random.Random(f"{seed}:neg:{split_name}")
        candidates: List[Tuple[str, str, str, str]] = []
        for inc_a, inc_b in itertools.combinations(inc_ids, 2):
            for img_a in incidents[inc_a]:
                for img_b in incidents[inc_b]:
                    candidates.append((inc_a, img_a, inc_b, img_b))

        rng.shuffle(candidates)
        n_pos = len(pos_by_split[split_name])
        target_neg = int(round(max(n_pos, 1) * neg_to_pos_ratio))
        selected = candidates[: min(target_neg, len(candidates))]

        neg_rows = [
            {
                "image_a": img_a,
                "image_b": img_b,
                "label": "0",
                "incident_a": inc_a,
                "incident_b": inc_b,
                "split": split_name,
            }
            for inc_a, img_a, inc_b, img_b in selected
        ]
        all_negatives.extend(neg_rows)

        combined = pos_by_split[split_name] + neg_rows
        rng.shuffle(combined)
        split_csv = dataset_root / "pairs" / f"{split_name}.csv"
        with split_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=PAIR_HEADERS)
            writer.writeheader()
            writer.writerows(combined)
        split_counts[split_name] = len(combined)

    neg_out = dataset_root / "pairs" / "negative_pairs.csv"
    with neg_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PAIR_HEADERS)
        writer.writeheader()
        writer.writerows(all_negatives)

    return all_negatives, split_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verified negative pairs and split CSVs.")
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    neg_rows, split_counts = generate_negative_pairs_and_splits(args.dataset_root, seed=args.seed)
    print(f"Generated {len(neg_rows)} verified negative pairs -> {args.dataset_root / 'pairs' / 'negative_pairs.csv'}")
    for name, count in split_counts.items():
        print(f"  {name}.csv: {count} total pairs")


if __name__ == "__main__":
    main()
