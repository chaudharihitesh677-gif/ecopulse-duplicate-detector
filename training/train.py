"""Efficient two-stage training script for EcoPulse SiameseWasteNet.

Efficiency & accuracy upgrades:
- Automatic mixed precision (AMP) on CUDA GPUs (2x faster on Google Colab T4)
- Two-stage training: frozen backbone warmup -> unfreeze top blocks with 10x lower LR
- Early stopping based on validation loss to prevent overfitting and save time
- Per-epoch positive vs. negative cosine similarity gap tracking
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader

from training.dataset_loader import (
    SiamesePairDataset,
    get_eval_transforms,
    get_train_transforms,
)
from training.siamese_network import ContrastiveLoss, SiameseWasteNet


def run_epoch(
    model: SiameseWasteNet,
    loader: DataLoader,
    criterion: ContrastiveLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> Tuple[float, float | None, float | None]:
    is_train = optimizer is not None
    model.train(is_train)
    use_amp = device.type == "cuda"

    total_loss = 0.0
    total_samples = 0
    pos_sims = []
    neg_sims = []

    with torch.set_grad_enabled(is_train):
        for img_a, img_b, labels in loader:
            img_a = img_a.to(device, non_blocking=use_amp)
            img_b = img_b.to(device, non_blocking=use_amp)
            labels = labels.to(device, non_blocking=use_amp)

            if is_train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                emb_a, emb_b = model(img_a, img_b)
                loss = criterion(emb_a, emb_b, labels)

            if is_train and optimizer is not None:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            with torch.no_grad():
                sims = SiameseWasteNet.cosine_similarity(emb_a.float(), emb_b.float())
                pos_mask = labels >= 0.5
                neg_mask = labels < 0.5
                if pos_mask.any():
                    pos_sims.append(float(sims[pos_mask].mean().item()))
                if neg_mask.any():
                    neg_sims.append(float(sims[neg_mask].mean().item()))

    avg_loss = total_loss / max(total_samples, 1)
    mean_pos = sum(pos_sims) / len(pos_sims) if pos_sims else None
    mean_neg = sum(neg_sims) / len(neg_sims) if neg_sims else None
    return avg_loss, mean_pos, mean_neg


def _build_optimizer(model: SiameseWasteNet, lr: float) -> torch.optim.Optimizer:
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in model.projection.parameters() if p.requires_grad]
    param_groups = [{"params": head_params, "lr": lr}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * 0.1})
    return torch.optim.AdamW(param_groups, weight_decay=1e-4)


def train(
    train_csv: Path,
    val_csv: Path,
    root_dir: Path,
    output_path: Path,
    backbone: str = "efficientnet_b0",
    embedding_dim: int = 256,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    margin: float = 1.0,
    unfreeze_epoch: int = 6,
    unfreeze_blocks: int = 2,
    patience: int = 6,
) -> None:
    train_ds = SiamesePairDataset(train_csv, root_dir=root_dir, transform=get_train_transforms())
    val_ds = SiamesePairDataset(val_csv, root_dir=root_dir, transform=get_eval_transforms())

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Training or validation pair CSV is empty. Collect real incident photos first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    print(f"Training SiameseWasteNet ({backbone}) on {device} | AMP={use_cuda}")
    print(f"Pairs -> train: {len(train_ds)}, validation: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=2 if use_cuda else 0,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2 if use_cuda else 0,
        pin_memory=use_cuda,
    )

    model = SiameseWasteNet(
        backbone_name=backbone,
        embedding_dim=embedding_dim,
        pretrained=True,
        freeze_backbone=True,
    ).to(device)

    criterion = ContrastiveLoss(margin=margin)
    optimizer = _build_optimizer(model, lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda) if use_cuda else None

    best_val_loss = float("inf")
    epochs_no_improve = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        if unfreeze_blocks > 0 and epoch == unfreeze_epoch:
            n_params = model.unfreeze_top_blocks(unfreeze_blocks)
            optimizer = _build_optimizer(model, lr=lr * 0.5)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=2
            )
            print(f"--- Stage 2 Fine-Tuning: unfroze top {unfreeze_blocks} blocks ({n_params:,} params) ---")

        train_loss, _, _ = run_epoch(model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler)
        val_loss, val_pos, val_neg = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        marker = ""
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone_name": backbone,
                    "embedding_dim": embedding_dim,
                    "margin": margin,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch,
                    "model_version": f"siamese_{backbone}_ep{epoch}",
                },
                output_path,
            )
            marker = "  <-- saved best"
        else:
            epochs_no_improve += 1

        gap_str = (
            f"pos_sim={val_pos:.3f} neg_sim={val_neg:.3f}"
            if (val_pos is not None and val_neg is not None)
            else f"pos_sim={val_pos:.3f} (no neg pairs in val)"
            if val_pos is not None
            else "n/a"
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | {gap_str}{marker}"
        )

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after {patience} epochs without validation improvement.")
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Efficient two-stage training for EcoPulse SiameseWasteNet.")
    parser.add_argument("--train-csv", type=Path, default=Path("dataset/pairs/train.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("dataset/pairs/validation.csv"))
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("models/siamese_best.pt"))
    parser.add_argument("--backbone", type=str, default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--unfreeze-epoch", type=int, default=6)
    parser.add_argument("--unfreeze-blocks", type=int, default=2)
    parser.add_argument("--patience", type=int, default=6)
    args = parser.parse_args()

    train(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        root_dir=args.root_dir,
        output_path=args.output,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        unfreeze_epoch=args.unfreeze_epoch,
        unfreeze_blocks=args.unfreeze_blocks,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
