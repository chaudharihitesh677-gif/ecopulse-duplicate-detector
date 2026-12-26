"""Runtime inference wrapper for the custom trained SiameseWasteNet.

If no trained checkpoint exists yet in `models/siamese_best.pt`, this module
explicitly reports `status="MODEL_NOT_TRAINED"` so the Decision Engine never
pretends the custom Siamese model is trained.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Optional, Union

from PIL import Image, UnidentifiedImageError

ImageInput = Union[str, Path, bytes]


@dataclass(frozen=True)
class SiamesePrediction:
    status: str  # "OK", "MODEL_NOT_TRAINED", "CORRUPTED_IMAGE", "MODEL_ERROR"
    similarity_score: Optional[float]
    euclidean_distance: Optional[float]
    same_incident: Optional[bool]
    threshold: Optional[float]
    model_version: str
    error: Optional[str] = None


class SiamesePredictor:
    """Loads a trained Siamese checkpoint and scores pairs of waste photos."""

    def __init__(
        self,
        checkpoint_path: Path = Path("models/siamese_best.pt"),
        similarity_threshold: float = 0.75,
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.similarity_threshold = similarity_threshold
        self._device = device
        self._model = None
        self._transform = None
        self.model_version = "trained_checkpoint_ready" if self.checkpoint_path.is_file() else "untrained"

    @property
    def is_trained(self) -> bool:
        return self.checkpoint_path.is_file()

    def _load_model(self) -> None:
        if self._model is not None:
            return
        import torch
        from training.dataset_loader import get_eval_transforms
        from training.siamese_network import SiameseWasteNet

        resolved_device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = resolved_device
        ckpt = torch.load(self.checkpoint_path, map_location=resolved_device, weights_only=True)

        model = SiameseWasteNet(
            backbone_name=ckpt["backbone_name"],
            embedding_dim=ckpt["embedding_dim"],
            pretrained=False,
            freeze_backbone=False,
        ).to(resolved_device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        self._model = model
        self._transform = get_eval_transforms()
        self.model_version = str(ckpt.get("model_version", "siamese_trained"))

    @staticmethod
    def _open_rgb(source: ImageInput) -> Image.Image:
        if isinstance(source, bytes):
            with Image.open(BytesIO(source)) as img:
                return img.convert("RGB")
        with Image.open(source) as img:
            return img.convert("RGB")

    def predict_pair(self, source_a: ImageInput, source_b: ImageInput) -> SiamesePrediction:
        if not self.is_trained:
            return SiamesePrediction(
                status="MODEL_NOT_TRAINED",
                similarity_score=None,
                euclidean_distance=None,
                same_incident=None,
                threshold=None,
                model_version="untrained",
                error="No trained Siamese checkpoint found. Collect real labelled pairs and run training/train.py.",
            )

        try:
            img_a = self._open_rgb(source_a)
            img_b = self._open_rgb(source_b)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return SiamesePrediction(
                status="CORRUPTED_IMAGE",
                similarity_score=None,
                euclidean_distance=None,
                same_incident=None,
                threshold=self.similarity_threshold,
                model_version=self.model_version,
                error=str(exc),
            )

        try:
            import torch
            from training.siamese_network import SiameseWasteNet

            self._load_model()
            assert self._transform is not None and self._model is not None
            t_a = self._transform(img_a).unsqueeze(0).to(self._device)
            t_b = self._transform(img_b).unsqueeze(0).to(self._device)
            with torch.no_grad():
                emb_a, emb_b = self._model(t_a, t_b)
                sim = float(SiameseWasteNet.cosine_similarity(emb_a, emb_b).item())
                dist = float(SiameseWasteNet.euclidean_distance(emb_a, emb_b).item())
            return SiamesePrediction(
                status="OK",
                similarity_score=round(sim, 4),
                euclidean_distance=round(dist, 4),
                same_incident=sim >= self.similarity_threshold,
                threshold=self.similarity_threshold,
                model_version=self.model_version,
            )
        except Exception as exc:  # pragma: no cover
            return SiamesePrediction(
                status="MODEL_ERROR",
                similarity_score=None,
                euclidean_distance=None,
                same_incident=None,
                threshold=self.similarity_threshold,
                model_version=self.model_version,
                error=str(exc),
            )
