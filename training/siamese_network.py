"""Shared-weight Siamese Neural Network for cross-angle waste incident matching.

Component 2 of EcoPulse Duplicate Waste Incident Detector.
Supports two-stage transfer learning:
- Stage 1: Frozen pre-trained backbone + trainable projection head.
- Stage 2: Unfreeze top backbone blocks (`unfreeze_top_blocks`) with lower LR
  so visual features adapt to real street waste and surrounding landmarks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class SiameseWasteNet(nn.Module):
    """Shared-weight twin network producing L2-normalized incident embeddings."""

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        embedding_dim: int = 256,
        pretrained: bool = True,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.embedding_dim = embedding_dim

        if self.backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.efficientnet_b0(weights=weights)
            in_features = backbone.classifier[1].in_features
            backbone.classifier = nn.Identity()
        elif self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            backbone = models.resnet50(weights=weights)
            in_features = backbone.fc.in_features
            backbone.fc = nn.Identity()
        else:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. Choose 'efficientnet_b0' or 'resnet50'."
            )

        self.backbone = backbone
        if freeze_backbone:
            self.set_backbone_trainable(False)

        self.projection = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(512, embedding_dim),
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = trainable

    def unfreeze_top_blocks(self, num_blocks: int = 2) -> int:
        """Unfreeze the last `num_blocks` stages of the backbone for Stage-2 fine-tuning."""
        if num_blocks <= 0:
            return 0
        unfrozen = 0
        if self.backbone_name == "efficientnet_b0" and hasattr(self.backbone, "features"):
            blocks = list(self.backbone.features.children())
            for block in blocks[-num_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True
                    unfrozen += param.numel()
        elif self.backbone_name == "resnet50":
            stages = [self.backbone.layer3, self.backbone.layer4]
            for stage in stages[-num_blocks:]:
                for param in stage.parameters():
                    param.requires_grad = True
                    unfrozen += param.numel()
        return unfrozen

    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        projected = self.projection(features)
        return F.normalize(projected, p=2, dim=1)

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb_a = self.forward_once(img_a)
        emb_b = self.forward_once(img_b)
        return emb_a, emb_b

    @staticmethod
    def cosine_similarity(emb_a: torch.Tensor, emb_b: torch.Tensor) -> torch.Tensor:
        return F.cosine_similarity(emb_a, emb_b, dim=1)

    @staticmethod
    def euclidean_distance(emb_a: torch.Tensor, emb_b: torch.Tensor) -> torch.Tensor:
        return F.pairwise_distance(emb_a, emb_b, p=2)


class ContrastiveLoss(nn.Module):
    """Contrastive loss for Siamese pairs (label=1 same incident, label=0 different)."""

    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        self.margin = margin

    def forward(
        self, emb_a: torch.Tensor, emb_b: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        distances = F.pairwise_distance(emb_a, emb_b, p=2)
        pos_loss = labels * torch.pow(distances, 2)
        neg_loss = (1.0 - labels) * torch.pow(torch.clamp(self.margin - distances, min=0.0), 2)
        return torch.mean(0.5 * (pos_loss + neg_loss))
