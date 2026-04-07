"""
tests/test_patch_generator.py
------------------------------
Unit tests for patch extraction logic.
Run with:  pytest tests/ -v
"""

import numpy as np
import pytest

from src.data.patch_generator import extract_patches, downsample


class TestExtractPatches:
    def test_correct_patch_count(self):
        """Verify the number of extracted patches matches expected count."""
        image = np.random.rand(128, 128).astype(np.float32)
        patches = extract_patches(image, patch_size=32, stride=32)
        # 128/32 = 4 horizontally × 4 vertically = 16 patches
        assert patches.shape == (16, 32, 32), f"Got shape {patches.shape}"

    def test_patch_values_in_range(self):
        """Patches must preserve value range of source image."""
        image = np.random.rand(64, 64).astype(np.float32)
        patches = extract_patches(image, patch_size=16, stride=8)
        assert patches.min() >= 0.0
        assert patches.max() <= 1.0

    def test_returns_empty_when_image_too_small(self):
        """Return 0 patches if image smaller than patch_size."""
        image = np.random.rand(10, 10).astype(np.float32)
        patches = extract_patches(image, patch_size=32, stride=8)
        assert patches.shape[0] == 0


class TestDownsample:
    def test_output_shape_matches_input(self):
        """LR patch upsampled back should match HR patch shape."""
        hr = np.random.rand(64, 64).astype(np.float32)
        lr = downsample(hr, scale=4)
        assert lr.shape == hr.shape, f"Expected {hr.shape}, got {lr.shape}"

    def test_output_dtype_is_float32(self):
        hr = np.random.rand(32, 32).astype(np.float32)
        lr = downsample(hr, scale=2)
        assert lr.dtype == np.float32
