"""Exact (SHA-256) and perceptual (pHash) image duplicate detection.

Used as a fast pre-check before running deep visual embeddings and the
Siamese Network. SHA-256 catches byte-identical reuse; pHash catches
resized or re-compressed copies. Neither replaces cross-angle matching.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

try:
    import imagehash  # type: ignore
except ImportError:  # pragma: no cover - fallback when imagehash is absent
    imagehash = None

from config import settings


ImageInput = Union[str, Path, bytes]


@dataclass(frozen=True)
class ImageHashResult:
    status: str  # "OK", "CORRUPTED_IMAGE", "UNSUPPORTED_FORMAT", "FILE_TOO_LARGE", "NOT_FOUND"
    sha256: Optional[str] = None
    phash: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class HashComparisonResult:
    exact_match: bool
    near_duplicate: bool
    hamming_distance: Optional[int]
    threshold: int
    status: str


def _load_bytes(source: ImageInput) -> tuple[Optional[bytes], Optional[str]]:
    """Read raw bytes and validate extension and file size."""
    if isinstance(source, bytes):
        raw = source
    else:
        path = Path(source)
        if not path.is_file():
            return None, "NOT_FOUND"
        if path.suffix.lower() not in settings.allowed_image_extensions:
            return None, "UNSUPPORTED_FORMAT"
        raw = path.read_bytes()

    if len(raw) == 0:
        return None, "CORRUPTED_IMAGE"
    if len(raw) > settings.max_image_size_bytes:
        return None, "FILE_TOO_LARGE"
    return raw, None


def _compute_phash_fallback(img: Image.Image, hash_size: int = 8) -> str:
    """Pure-NumPy 64-bit DCT perceptual hash fallback if ImageHash isn't installed."""
    highfreq_factor = 4
    img_size = hash_size * highfreq_factor
    gray = img.convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)

    # 2D DCT-II via separable cosine matrix
    n = img_size
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    dct_mat = np.cos(np.pi * (2 * i + 1) * k / (2.0 * n))
    dct_mat[0, :] *= 1.0 / np.sqrt(2.0)
    dct_mat *= np.sqrt(2.0 / n)

    dct_2d = dct_mat @ pixels @ dct_mat.T
    dct_low = dct_2d[:hash_size, :hash_size]
    median = np.median(dct_low[1:, 1:])
    bits = (dct_low > median).flatten()

    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:0{hash_size * hash_size // 4}x}"


def compute_image_hashes(source: ImageInput) -> ImageHashResult:
    """Compute SHA-256 and perceptual hash (pHash) safely for an image path or bytes."""
    raw, err = _load_bytes(source)
    if err is not None or raw is None:
        return ImageHashResult(status=err or "CORRUPTED_IMAGE", error=err)

    sha256_hex = hashlib.sha256(raw).hexdigest()

    try:
        with Image.open(BytesIO(raw)) as img:
            img.verify()
        with Image.open(BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
            if imagehash is not None:
                phash_hex = str(imagehash.phash(rgb))
            else:
                phash_hex = _compute_phash_fallback(rgb)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ImageHashResult(
            status="CORRUPTED_IMAGE",
            sha256=sha256_hex,
            error=f"Unable to decode image: {exc}",
        )

    return ImageHashResult(
        status="OK",
        sha256=sha256_hex,
        phash=phash_hex,
        width=width,
        height=height,
    )


def hamming_distance_hex(hash_a: str, hash_b: str) -> int:
    """Compute bit-level Hamming distance between two hex perceptual hashes."""
    if len(hash_a) != len(hash_b):
        raise ValueError("Perceptual hashes must have equal hex length.")
    xor_val = int(hash_a, 16) ^ int(hash_b, 16)
    return xor_val.bit_count()


def compare_hashes(
    hash_a: ImageHashResult,
    hash_b: ImageHashResult,
    max_hamming_distance: Optional[int] = None,
) -> HashComparisonResult:
    """Compare two ImageHashResult objects for exact or near-duplicate matches."""
    threshold = (
        settings.phash_max_hamming_distance
        if max_hamming_distance is None
        else max_hamming_distance
    )

    if hash_a.status != "OK" or hash_b.status != "OK":
        return HashComparisonResult(
            exact_match=False,
            near_duplicate=False,
            hamming_distance=None,
            threshold=threshold,
            status="INVALID_IMAGE",
        )

    exact = bool(hash_a.sha256 and hash_a.sha256 == hash_b.sha256)
    distance = (
        hamming_distance_hex(hash_a.phash, hash_b.phash)
        if hash_a.phash and hash_b.phash
        else None
    )
    near_dup = exact or (distance is not None and distance <= threshold)

    return HashComparisonResult(
        exact_match=exact,
        near_duplicate=near_dup,
        hamming_distance=distance,
        threshold=threshold,
        status="OK",
    )
