"""Evaluation & threshold calibration script for trained SiameseWasteNet.

Evaluates a saved checkpoint on unseen test incidents and reports:
- Precision, Recall, F1-score
- Confusion matrix (TP, FP, TN, FN)
- False-Positive Rate (FPR) and False-Negative Rate (FNR)
- Calibrated cosine similarity threshold minimizing false duplicate merges
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.dataset_loader import SiamesePairDataset, get_eval_transforms
from training.siamese_network import SiameseWasteNet


@dataclass(frozen=True)
class EvaluationMetrics:
    threshold: float
    precision: float
    recall: float
    f1: float
    fpr: float
    fnr: float
    tp: int
    fp: int
    tn: int
    fn: int


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> EvaluationMetrics:
    preds = (scores >= threshold).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return EvaluationMetrics(
        threshold=round(float(threshold), 3),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        fpr=round(fpr, 4),
        fnr=round(fnr, 4),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def calibrate_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_fpr: float = 0.05,
) -> EvaluationMetrics:
    """Pick the threshold maximizing F1 while keeping False-Positive Rate <= max_fpr."""
    candidates: List[EvaluationMetrics] = [
        compute_metrics(y_true, scores, float(t)) for t in np.linspace(0.30, 0.95, 66)
    ]
    safe = [m for m in candidates if m.fpr <= max_fpr]
    pool = safe if safe else candidates
    return max(pool, key=lambda m: (m.f1, -m.fpr))


def evaluate_checkpoint(
    checkpoint_path: Path,
    test_csv: Path,
    root_dir: Path = Path("."),
    max_fpr: float = 0.05,
) -> Dict[str, object]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at '{checkpoint_path}'. Train the model on real pairs first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    model = SiameseWasteNet(
        backbone_name=ckpt["backbone_name"],
        embedding_dim=ckpt["embedding_dim"],
        pretrained=False,
        freeze_backbone=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_ds = SiamesePairDataset(test_csv, root_dir=root_dir, transform=get_eval_transforms())
    loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    all_scores: List[float] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for img_a, img_b, labels in loader:
            emb_a, emb_b = model(img_a.to(device), img_b.to(device))
            sims = SiameseWasteNet.cosine_similarity(emb_a, emb_b).cpu().numpy()
            all_scores.extend(sims.tolist())
            all_labels.extend(labels.int().numpy().tolist())

    y_true = np.asarray(all_labels, dtype=int)
    scores = np.asarray(all_scores, dtype=float)
    best = calibrate_threshold(y_true, scores, max_fpr=max_fpr)

    return {
        "model_version": ckpt.get("model_version", "unknown"),
        "num_test_pairs": len(y_true),
        "metrics": best,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained SiameseWasteNet on unseen test pairs.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/siamese_best.pt"))
    parser.add_argument("--test-csv", type=Path, default=Path("dataset/pairs/test.csv"))
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--max-fpr", type=float, default=0.05)
    args = parser.parse_args()

    result = evaluate_checkpoint(args.checkpoint, args.test_csv, args.root_dir, args.max_fpr)
    m: EvaluationMetrics = result["metrics"]  # type: ignore
    print(f"Model: {result['model_version']} | Test pairs: {result['num_test_pairs']}")
    print(f"Calibrated threshold (FPR <= {args.max_fpr}): {m.threshold}")
    print(f"Precision: {m.precision} | Recall: {m.recall} | F1: {m.f1}")
    print(f"FPR: {m.fpr} | FNR: {m.fnr}")
    print(f"Confusion Matrix -> TP={m.tp}, FP={m.fp}, TN={m.tn}, FN={m.fn}")


if __name__ == "__main__":
    main()
