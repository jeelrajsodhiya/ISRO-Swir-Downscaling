"""
tests/test_preprocess.py
-------------------------
Unit tests for src/data/preprocess.py — Wald's protocol downscaling pipeline.

Covers:
  • downscale_image — shape, dtype, value range, interpolation variants
  • upscale_image   — shape, dtype, value range
  • generate_lr_hr_pair — shapes, pair consistency, noise injection
  • add_gaussian_noise / add_sensor_noise — range, determinism
  • batch_process   — directory scan, output file creation
  • error paths     — bad scale factors, non-2D input, missing dir

Run with:  pytest tests/test_preprocess.py -v
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.data.preprocess import (
    VALID_SCALES,
    add_gaussian_noise,
    add_sensor_noise,
    downscale_image,
    generate_lr_hr_pair,
    generate_multi_scale_pairs,
    normalize,
    upscale_image,
    batch_process,
)

# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def hr_image() -> np.ndarray:
    """256×256 synthetic normalised SWIR image."""
    rng = np.random.default_rng(0)
    return rng.random((256, 256)).astype(np.float32)


@pytest.fixture
def tiny_image() -> np.ndarray:
    """8×8 image — minimum useful size for ×2 scale."""
    return np.random.rand(8, 8).astype(np.float32)


# ===========================================================================
# downscale_image
# ===========================================================================

class TestDownscaleImage:
    @pytest.mark.parametrize("scale", [2, 4])
    def test_output_shape(self, hr_image, scale):
        H, W = hr_image.shape
        lr = downscale_image(hr_image, scale_factor=scale)
        assert lr.shape == (H // scale, W // scale)

    @pytest.mark.parametrize("method", ["nearest", "bilinear", "bicubic"])
    def test_all_interpolation_methods(self, hr_image, method):
        lr = downscale_image(hr_image, scale_factor=4, method=method)
        assert lr.shape == (64, 64)
        assert lr.dtype == np.float32

    def test_output_range_clipped(self, hr_image):
        lr = downscale_image(hr_image, scale_factor=2)
        assert lr.min() >= 0.0 - 1e-6
        assert lr.max() <= 1.0 + 1e-6

    def test_output_dtype_float32(self, hr_image):
        lr = downscale_image(hr_image, scale_factor=4)
        assert lr.dtype == np.float32

    def test_invalid_scale_raises(self, hr_image):
        with pytest.raises(ValueError, match="Unsupported scale_factor"):
            downscale_image(hr_image, scale_factor=3)

    def test_non_2d_input_raises(self):
        bad = np.random.rand(3, 64, 64).astype(np.float32)
        with pytest.raises(ValueError, match="2-D"):
            downscale_image(bad, scale_factor=2)

    def test_image_too_small_raises(self, tiny_image):
        """4×4 image cannot be downscaled ×4 without producing 1×1."""
        tiny = np.random.rand(3, 3).astype(np.float32)
        with pytest.raises(ValueError, match="too small"):
            downscale_image(tiny, scale_factor=4)

    def test_unsupported_method_raises(self, hr_image):
        with pytest.raises(ValueError, match="Unsupported interpolation"):
            downscale_image(hr_image, scale_factor=2, method="lanczos")  # type: ignore


# ===========================================================================
# upscale_image
# ===========================================================================

class TestUpscaleImage:
    def test_output_matches_target_shape(self, hr_image):
        lr = downscale_image(hr_image, scale_factor=4)
        lr_up = upscale_image(lr, target_shape=hr_image.shape)
        assert lr_up.shape == hr_image.shape

    @pytest.mark.parametrize("method", ["nearest", "bilinear", "bicubic"])
    def test_all_methods_produce_correct_shape(self, hr_image, method):
        lr = downscale_image(hr_image, scale_factor=2)
        lr_up = upscale_image(lr, target_shape=hr_image.shape, method=method)
        assert lr_up.shape == hr_image.shape

    def test_output_dtype_float32(self, hr_image):
        lr = downscale_image(hr_image, scale_factor=4)
        lr_up = upscale_image(lr, target_shape=hr_image.shape)
        assert lr_up.dtype == np.float32

    def test_output_range_clipped(self, hr_image):
        lr = downscale_image(hr_image, scale_factor=4)
        lr_up = upscale_image(lr, target_shape=hr_image.shape)
        assert lr_up.min() >= 0.0 - 1e-6
        assert lr_up.max() <= 1.0 + 1e-6

    def test_non_2d_input_raises(self):
        bad = np.random.rand(2, 64, 64).astype(np.float32)
        with pytest.raises(ValueError, match="2-D"):
            upscale_image(bad, target_shape=(128, 128))


# ===========================================================================
# generate_lr_hr_pair
# ===========================================================================

class TestGenerateLrHrPair:
    @pytest.mark.parametrize("scale", VALID_SCALES)
    def test_hr_lr_same_shape(self, hr_image, scale):
        pair = generate_lr_hr_pair(hr_image, scale_factor=scale)
        assert pair["lr"].shape == pair["hr"].shape, (
            f"LR and HR shapes must match; got lr={pair['lr'].shape}, hr={pair['hr'].shape}"
        )

    @pytest.mark.parametrize("scale", VALID_SCALES)
    def test_lr_small_shape(self, hr_image, scale):
        H, W = hr_image.shape
        pair = generate_lr_hr_pair(hr_image, scale_factor=scale)
        assert pair["lr_small"].shape == (H // scale, W // scale)

    def test_hr_equals_input(self, hr_image):
        """HR in the pair should be the (clipped) original image."""
        pair = generate_lr_hr_pair(hr_image, scale_factor=4)
        np.testing.assert_array_almost_equal(pair["hr"], np.clip(hr_image, 0, 1))

    def test_all_outputs_float32(self, hr_image):
        pair = generate_lr_hr_pair(hr_image, scale_factor=4)
        for key, arr in pair.items():
            assert arr.dtype == np.float32, f"Key '{key}' has dtype {arr.dtype}"

    def test_all_outputs_in_valid_range(self, hr_image):
        pair = generate_lr_hr_pair(hr_image, scale_factor=4)
        for key, arr in pair.items():
            assert arr.min() >= -1e-6, f"'{key}' has values below 0"
            assert arr.max() <= 1.0 + 1e-6, f"'{key}' has values above 1"

    def test_gaussian_noise_changes_lr_small(self, hr_image):
        pair_clean = generate_lr_hr_pair(hr_image, scale_factor=4, noise_type=None)
        pair_noisy = generate_lr_hr_pair(hr_image, scale_factor=4,
                                         noise_type="gaussian", noise_std=0.05,
                                         noise_seed=42)
        # LR_small should differ after noise injection
        assert not np.allclose(pair_clean["lr_small"], pair_noisy["lr_small"])

    def test_sensor_noise_applied(self, hr_image):
        pair_noisy = generate_lr_hr_pair(hr_image, scale_factor=4,
                                         noise_type="sensor", noise_seed=7)
        assert pair_noisy["lr_small"].min() >= 0.0
        assert pair_noisy["lr_small"].max() <= 1.0

    def test_invalid_noise_type_raises(self, hr_image):
        with pytest.raises(ValueError, match="Unknown noise_type"):
            generate_lr_hr_pair(hr_image, scale_factor=4, noise_type="salt_pepper")  # type: ignore

    def test_down_bilinear_up_bicubic(self, hr_image):
        pair = generate_lr_hr_pair(
            hr_image, scale_factor=2, down_method="bilinear", up_method="bicubic"
        )
        assert pair["lr"].shape == hr_image.shape


# ===========================================================================
# generate_multi_scale_pairs
# ===========================================================================

class TestMultiScale:
    def test_returns_both_scales(self, hr_image):
        pairs = generate_multi_scale_pairs(hr_image, scales=(2, 4))
        assert set(pairs.keys()) == {2, 4}

    def test_each_pair_has_correct_shape(self, hr_image):
        pairs = generate_multi_scale_pairs(hr_image, scales=(2, 4))
        for scale, pair in pairs.items():
            assert pair["lr"].shape == hr_image.shape
            H, W = hr_image.shape
            assert pair["lr_small"].shape == (H // scale, W // scale)


# ===========================================================================
# Noise functions
# ===========================================================================

class TestNoiseSimulation:
    def test_gaussian_output_range(self, hr_image):
        noisy = add_gaussian_noise(hr_image, std=0.05)
        assert noisy.min() >= 0.0 - 1e-6
        assert noisy.max() <= 1.0 + 1e-6

    def test_gaussian_is_deterministic_with_seed(self, hr_image):
        n1 = add_gaussian_noise(hr_image, std=0.05, seed=42)
        n2 = add_gaussian_noise(hr_image, std=0.05, seed=42)
        np.testing.assert_array_equal(n1, n2)

    def test_gaussian_different_without_seed(self, hr_image):
        n1 = add_gaussian_noise(hr_image, std=0.05)
        n2 = add_gaussian_noise(hr_image, std=0.05)
        # Statistically: two unseeded calls should differ
        assert not np.allclose(n1, n2)

    def test_sensor_noise_output_range(self, hr_image):
        noisy = add_sensor_noise(hr_image, gaussian_std=0.01, poisson_scale=0.01)
        assert noisy.min() >= 0.0 - 1e-6
        assert noisy.max() <= 1.0 + 1e-6

    def test_sensor_noise_output_dtype(self, hr_image):
        noisy = add_sensor_noise(hr_image)
        assert noisy.dtype == np.float32


# ===========================================================================
# batch_process (uses tmp_path fixture)
# ===========================================================================

class TestBatchProcess:
    def test_creates_output_directories(self, tmp_path):
        """batch_process should create lr/, hr/, lr_small/ subdirs."""
        input_dir  = tmp_path / "processed"
        output_dir = tmp_path / "out"
        input_dir.mkdir()

        # Create two synthetic .npy images
        for i in range(2):
            arr = np.random.rand(64, 64).astype(np.float32)
            np.save(input_dir / f"image_{i:02d}.npy", arr)

        batch_process(
            input_dir=input_dir,
            output_dir=output_dir,
            scale_factor=2,
        )

        assert (output_dir / "hr").is_dir()
        assert (output_dir / "lr").is_dir()
        assert (output_dir / "lr_small").is_dir()

    def test_output_files_created(self, tmp_path):
        input_dir  = tmp_path / "processed"
        output_dir = tmp_path / "out"
        input_dir.mkdir()

        stems = ["sceneA", "sceneB"]
        for stem in stems:
            np.save(input_dir / f"{stem}.npy",
                    np.random.rand(32, 32).astype(np.float32))

        result = batch_process(
            input_dir=input_dir,
            output_dir=output_dir,
            scale_factor=2,
        )

        assert len(result) == 2
        for stem in stems:
            assert (output_dir / "hr" / f"{stem}.npy").exists()
            assert (output_dir / "lr" / f"{stem}.npy").exists()

    def test_skip_existing_when_overwrite_false(self, tmp_path):
        input_dir  = tmp_path / "processed"
        output_dir = tmp_path / "out"
        input_dir.mkdir()
        np.save(input_dir / "img.npy", np.random.rand(32, 32).astype(np.float32))

        # First run
        batch_process(input_dir, output_dir, scale_factor=2, overwrite=False)

        # Mark existing output with a sentinel
        hr_file = output_dir / "hr" / "img.npy"
        sentinel = np.zeros((32, 32), dtype=np.float32)
        np.save(hr_file, sentinel)

        # Second run should skip (overwrite=False)
        batch_process(input_dir, output_dir, scale_factor=2, overwrite=False)
        result = np.load(hr_file)
        # File should still be our sentinel zeros
        assert (result == 0).all()

    def test_overwrite_true_replaces_file(self, tmp_path):
        input_dir  = tmp_path / "processed"
        output_dir = tmp_path / "out"
        input_dir.mkdir()

        img = np.random.rand(32, 32).astype(np.float32)
        np.save(input_dir / "img.npy", img)

        batch_process(input_dir, output_dir, scale_factor=2, overwrite=False)

        # Plant sentinel
        hr_file = output_dir / "hr" / "img.npy"
        np.save(hr_file, np.zeros((32, 32), dtype=np.float32))

        # Second run with overwrite=True must regenerate
        batch_process(input_dir, output_dir, scale_factor=2, overwrite=True)
        result = np.load(hr_file)
        # Result should not be all-zeros any more
        assert not (result == 0).all()

    def test_missing_input_dir_raises(self):
        with pytest.raises(FileNotFoundError):
            batch_process(
                input_dir="/nonexistent/dir",
                output_dir="/tmp/out",
                scale_factor=4,
            )

    def test_empty_input_dir_returns_empty_list(self, tmp_path):
        """Empty directory should return an empty processed list."""
        input_dir  = tmp_path / "empty"
        output_dir = tmp_path / "out"
        input_dir.mkdir()

        result = batch_process(input_dir, output_dir, scale_factor=4)
        assert result == []
