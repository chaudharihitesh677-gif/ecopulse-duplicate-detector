"""Phase 3 Baseline Detector tests: SHA-256, pHash, and Image Embeddings.

Covers:
- Test Case C: Exact same photo reused (SHA-256 + pHash match)
- Test Case D: Resized / re-compressed photo (pHash near-duplicate)
- Test Case G: Corrupted / unsupported image handling without crashing
- Embedding extraction, L2 normalization, disk caching, and candidate ranking
"""

from __future__ import annotations

import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from detector.embedding_extractor import ImageEmbeddingExtractor, cosine_similarity
from detector.image_hash import compare_hashes, compute_image_hashes


def _make_scene_image(seed: int, size: tuple[int, int] = (256, 256)) -> Image.Image:
    """Create a deterministic patterned image for unit testing hashing & pipeline wiring."""
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 220, size=(16, 16, 3), dtype=np.uint8)
    img = Image.fromarray(base, mode="RGB").resize(size, Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(img)
    for _ in range(6):
        x0, y0 = int(rng.integers(0, size[0] // 2)), int(rng.integers(0, size[1] // 2))
        x1, y1 = int(rng.integers(size[0] // 2, size[0])), int(rng.integers(size[1] // 2, size[1]))
        color = tuple(int(c) for c in rng.integers(0, 255, size=3))
        draw.rectangle([x0, y0, x1, y1], fill=color)
    return img


def _to_jpeg_bytes(img: Image.Image, quality: int = 92) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _lightweight_histogram_encoder(img: Image.Image) -> np.ndarray:
    """Fast deterministic encoder used for offline unit tests (no weight download)."""
    resized = img.resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    hists = [np.histogram(arr[:, :, ch], bins=16, range=(0, 256))[0] for ch in range(3)]
    return np.concatenate(hists).astype(np.float32)


class TestBaselineDetector(unittest.TestCase):
    def test_case_c_exact_photo_reused(self) -> None:
        raw = _to_jpeg_bytes(_make_scene_image(seed=101))
        h1 = compute_image_hashes(raw)
        h2 = compute_image_hashes(raw)

        self.assertEqual(h1.status, "OK")
        self.assertEqual(h1.sha256, h2.sha256)

        cmp_res = compare_hashes(h1, h2)
        self.assertTrue(cmp_res.exact_match)
        self.assertTrue(cmp_res.near_duplicate)
        self.assertEqual(cmp_res.hamming_distance, 0)

    def test_case_d_resized_and_recompressed_photo(self) -> None:
        original = _make_scene_image(seed=202, size=(320, 240))
        modified = original.resize((160, 120), Image.Resampling.LANCZOS)

        h_orig = compute_image_hashes(_to_jpeg_bytes(original, quality=95))
        h_mod = compute_image_hashes(_to_jpeg_bytes(modified, quality=55))

        self.assertEqual(h_orig.status, "OK")
        self.assertEqual(h_mod.status, "OK")
        self.assertNotEqual(h_orig.sha256, h_mod.sha256)

        cmp_res = compare_hashes(h_orig, h_mod)
        self.assertFalse(cmp_res.exact_match)
        self.assertTrue(cmp_res.near_duplicate)
        self.assertIsNotNone(cmp_res.hamming_distance)
        self.assertLessEqual(cmp_res.hamming_distance, cmp_res.threshold)

    def test_unrelated_images_not_matched_by_hash(self) -> None:
        h_a = compute_image_hashes(_to_jpeg_bytes(_make_scene_image(seed=11)))
        h_b = compute_image_hashes(_to_jpeg_bytes(_make_scene_image(seed=999)))

        cmp_res = compare_hashes(h_a, h_b)
        self.assertFalse(cmp_res.exact_match)
        self.assertFalse(cmp_res.near_duplicate)

    def test_case_g_corrupted_and_unsupported_images(self) -> None:
        corrupt = compute_image_hashes(b"not-a-valid-image-bytes")
        self.assertEqual(corrupt.status, "CORRUPTED_IMAGE")

        with tempfile.TemporaryDirectory() as tmp:
            bad_ext = Path(tmp) / "report.txt"
            bad_ext.write_text("hello", encoding="utf-8")
            res = compute_image_hashes(bad_ext)
            self.assertEqual(res.status, "UNSUPPORTED_FORMAT")

    def test_embedding_extraction_normalization_cache_and_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            extractor = ImageEmbeddingExtractor(
                model_name="efficientnet_b0",
                cache_dir=Path(tmp),
                encoder_fn=_lightweight_histogram_encoder,
                model_version="test_hist_v1",
            )

            img_a = _to_jpeg_bytes(_make_scene_image(seed=42))
            img_a_small = _to_jpeg_bytes(
                _make_scene_image(seed=42).resize((128, 128), Image.Resampling.LANCZOS),
                quality=60,
            )
            img_b = _to_jpeg_bytes(_make_scene_image(seed=777))

            res_a = extractor.extract(img_a)
            self.assertEqual(res_a.status, "OK")
            self.assertIsNotNone(res_a.embedding)
            self.assertAlmostEqual(float(np.linalg.norm(res_a.embedding)), 1.0, places=5)

            # Verify disk cache file was created
            cache_files = list(Path(tmp).glob("*.npy"))
            self.assertEqual(len(cache_files), 1)

            # Candidate comparison ranks modified same scene above unrelated scene
            ranked = extractor.compare_against_candidates(
                img_a,
                [
                    ("EP102", "photo_b", img_b),
                    ("EP101", "photo_a_small", img_a_small),
                ],
            )
            self.assertEqual(ranked[0].incident_id, "EP101")
            self.assertGreater(ranked[0].similarity_score, ranked[1].similarity_score)

            # Identical cosine similarity == 1.0
            self.assertAlmostEqual(
                cosine_similarity(res_a.embedding, res_a.embedding), 1.0, places=5
            )


if __name__ == "__main__":
    unittest.main()
