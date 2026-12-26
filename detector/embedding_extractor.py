"""Pre-trained image embedding extractor and cosine similarity matcher.

Component 1 of EcoPulse Duplicate Waste Incident Detector.
Converts waste photographs into L2-normalized feature vectors using a
pre-trained vision backbone (EfficientNet-B0 or ResNet50 via transfer
learning), caches embeddings by SHA-256 hash, and compares a new photo
against candidate incident photographs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from config import settings

ImageInput = Union[str, Path, bytes]


@dataclass(frozen=True)
class EmbeddingResult:
    status: str  # "OK", "CORRUPTED_IMAGE", "UNSUPPORTED_FORMAT", "FILE_TOO_LARGE", "NOT_FOUND", "MODEL_ERROR"
    embedding: Optional[np.ndarray]
    model_name: str
    model_version: str
    sha256: Optional[str] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class CandidateSimilarity:
    incident_id: str
    photo_id: str
    similarity_score: float
    model_name: str
    model_version: str
    status: str


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 copy of a 1D embedding vector."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two embeddings."""
    a = l2_normalize(emb_a)
    b = l2_normalize(emb_b)
    if a.shape != b.shape:
        raise ValueError(f"Embedding shape mismatch: {a.shape} vs {b.shape}")
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def _load_rgb_image(source: ImageInput) -> Tuple[Optional[Image.Image], Optional[str], Optional[str]]:
    """Validate and decode an image into RGB along with its SHA-256 key."""
    if isinstance(source, bytes):
        raw = source
    else:
        path = Path(source)
        if not path.is_file():
            return None, None, "NOT_FOUND"
        if path.suffix.lower() not in settings.allowed_image_extensions:
            return None, None, "UNSUPPORTED_FORMAT"
        raw = path.read_bytes()

    if len(raw) == 0:
        return None, None, "CORRUPTED_IMAGE"
    if len(raw) > settings.max_image_size_bytes:
        return None, None, "FILE_TOO_LARGE"

    sha256_hex = hashlib.sha256(raw).hexdigest()
    try:
        with Image.open(BytesIO(raw)) as img:
            img.verify()
        with Image.open(BytesIO(raw)) as img:
            rgb = img.convert("RGB")
        return rgb, sha256_hex, None
    except (UnidentifiedImageError, OSError, ValueError):
        return None, sha256_hex, "CORRUPTED_IMAGE"


class ImageEmbeddingExtractor:
    """Extracts and caches L2-normalized image embeddings using a pre-trained encoder.

    Supported built-in backbones:
    - 'efficientnet_b0' (default for CPU: lightweight ~20 MB, 1280-dim embeddings)
    - 'resnet50' (strong baseline ~98 MB, 2048-dim embeddings)

    A custom `encoder_fn(pil_image) -> np.ndarray` can be injected for unit testing.
    """

    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        cache_dir: Optional[Path] = None,
        device: Optional[str] = None,
        encoder_fn: Optional[Callable[[Image.Image], np.ndarray]] = None,
        model_version: Optional[str] = None,
    ) -> None:
        self.model_name = model_name.lower()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory_cache: Dict[str, np.ndarray] = {}
        self._encoder_fn = encoder_fn
        self._device = device
        self._torch_model = None
        self._preprocess = None
        self.model_version = model_version or self._default_version(self.model_name)

    @staticmethod
    def _default_version(model_name: str) -> str:
        if model_name == "efficientnet_b0":
            return "torchvision_efficientnet_b0_imagenet1k_v1"
        if model_name == "resnet50":
            return "torchvision_resnet50_imagenet1k_v2"
        return f"custom_{model_name}"

    def _ensure_torch_model(self) -> None:
        if self._torch_model is not None:
            return

        import torch
        import torch.nn as nn
        from torchvision import models

        resolved_device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = resolved_device

        if self.model_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
            backbone = models.efficientnet_b0(weights=weights)
            backbone.classifier = nn.Identity()
            self._preprocess = weights.transforms()
        elif self.model_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            backbone = models.resnet50(weights=weights)
            backbone.fc = nn.Identity()
            self._preprocess = weights.transforms()
        else:
            raise ValueError(
                f"Unsupported backbone '{self.model_name}'. Choose 'efficientnet_b0' or 'resnet50'."
            )

        backbone.eval()
        backbone.to(resolved_device)
        self._torch_model = backbone

    def _cache_file(self, sha256_hex: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        safe_ver = self.model_version.replace("/", "_")
        return self.cache_dir / f"{safe_ver}_{sha256_hex}.npy"

    def _encode_pil(self, rgb: Image.Image) -> np.ndarray:
        if self._encoder_fn is not None:
            return l2_normalize(self._encoder_fn(rgb))

        import torch

        self._ensure_torch_model()
        assert self._preprocess is not None and self._torch_model is not None
        tensor = self._preprocess(rgb).unsqueeze(0).to(self._device)
        with torch.no_grad():
            features = self._torch_model(tensor).squeeze(0).cpu().numpy()
        return l2_normalize(features)

    def extract(self, source: ImageInput, use_cache: bool = True) -> EmbeddingResult:
        """Extract an L2-normalized embedding from an image path or raw bytes."""
        rgb, sha256_hex, err = _load_rgb_image(source)
        if err is not None or rgb is None:
            return EmbeddingResult(
                status=err or "CORRUPTED_IMAGE",
                embedding=None,
                model_name=self.model_name,
                model_version=self.model_version,
                sha256=sha256_hex,
                error=err,
            )

        cache_key = f"{self.model_version}:{sha256_hex}"
        if use_cache and sha256_hex:
            if cache_key in self._memory_cache:
                return EmbeddingResult(
                    status="OK",
                    embedding=self._memory_cache[cache_key].copy(),
                    model_name=self.model_name,
                    model_version=self.model_version,
                    sha256=sha256_hex,
                )
            disk_path = self._cache_file(sha256_hex)
            if disk_path is not None and disk_path.is_file():
                cached = np.load(disk_path)
                self._memory_cache[cache_key] = cached
                return EmbeddingResult(
                    status="OK",
                    embedding=cached.copy(),
                    model_name=self.model_name,
                    model_version=self.model_version,
                    sha256=sha256_hex,
                )

        try:
            vec = self._encode_pil(rgb)
        except Exception as exc:  # pragma: no cover - runtime model error guard
            return EmbeddingResult(
                status="MODEL_ERROR",
                embedding=None,
                model_name=self.model_name,
                model_version=self.model_version,
                sha256=sha256_hex,
                error=str(exc),
            )

        if use_cache and sha256_hex:
            self._memory_cache[cache_key] = vec
            disk_path = self._cache_file(sha256_hex)
            if disk_path is not None:
                np.save(disk_path, vec)

        return EmbeddingResult(
            status="OK",
            embedding=vec.copy(),
            model_name=self.model_name,
            model_version=self.model_version,
            sha256=sha256_hex,
        )

    def compare_images(self, source_a: ImageInput, source_b: ImageInput) -> Tuple[Optional[float], str]:
        """Extract embeddings for two images and return (cosine_similarity, status)."""
        res_a = self.extract(source_a)
        if res_a.status != "OK" or res_a.embedding is None:
            return None, res_a.status

        res_b = self.extract(source_b)
        if res_b.status != "OK" or res_b.embedding is None:
            return None, res_b.status

        return cosine_similarity(res_a.embedding, res_b.embedding), "OK"

    def compare_against_candidates(
        self,
        query_source: ImageInput,
        candidates: Iterable[Tuple[str, str, Union[ImageInput, np.ndarray]]],
    ) -> List[CandidateSimilarity]:
        """Compare a new photo against (incident_id, photo_id, image_or_embedding) candidates.

        Returns results sorted from highest similarity to lowest.
        """
        query_res = self.extract(query_source)
        if query_res.status != "OK" or query_res.embedding is None:
            return [
                CandidateSimilarity(
                    incident_id="",
                    photo_id="",
                    similarity_score=0.0,
                    model_name=self.model_name,
                    model_version=self.model_version,
                    status=query_res.status,
                )
            ]

        matches: List[CandidateSimilarity] = []
        for incident_id, photo_id, item in candidates:
            if isinstance(item, np.ndarray):
                cand_vec = item
                cand_status = "OK"
            else:
                cand_res = self.extract(item)
                cand_vec = cand_res.embedding
                cand_status = cand_res.status

            if cand_status != "OK" or cand_vec is None:
                matches.append(
                    CandidateSimilarity(
                        incident_id=incident_id,
                        photo_id=photo_id,
                        similarity_score=0.0,
                        model_name=self.model_name,
                        model_version=self.model_version,
                        status=cand_status,
                    )
                )
                continue

            score = cosine_similarity(query_res.embedding, cand_vec)
            matches.append(
                CandidateSimilarity(
                    incident_id=incident_id,
                    photo_id=photo_id,
                    similarity_score=score,
                    model_name=self.model_name,
                    model_version=self.model_version,
                    status="OK",
                )
            )

        matches.sort(key=lambda m: (m.status == "OK", m.similarity_score), reverse=True)
        return matches
