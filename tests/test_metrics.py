"""
tests/test_metrics.py
----------------------
Unit tests for PSNR and SSIM metric functions.
Run with:  pytest tests/ -v
"""

import torch
import pytest

from src.training.metrics import calculate_psnr, calculate_ssim


class TestPSNR:
    def test_identical_images_gives_high_psnr(self):
        """Identical SR and HR should yield very high PSNR (clamped near inf)."""
        x = torch.rand(2, 1, 64, 64)
        psnr = calculate_psnr(x, x)
        assert psnr > 90, f"Expected PSNR > 90 for identical images, got {psnr}"

    def test_noisy_gives_lower_psnr(self):
        """Adding noise should reduce PSNR."""
        hr = torch.ones(2, 1, 64, 64) * 0.5
        sr = hr + torch.randn_like(hr) * 0.1
        psnr = calculate_psnr(sr.clamp(0, 1), hr)
        assert psnr < 40, f"PSNR should be lower for noisy image, got {psnr}"

    def test_output_is_scalar(self):
        sr = torch.rand(4, 1, 32, 32)
        hr = torch.rand(4, 1, 32, 32)
        result = calculate_psnr(sr, hr)
        assert isinstance(result.item(), float)

    def test_output_is_positive(self):
        sr = torch.rand(2, 1, 64, 64)
        hr = torch.rand(2, 1, 64, 64)
        assert calculate_psnr(sr, hr) > 0

    def test_zero_mse_gives_inf(self):
        x = torch.ones(1, 1, 32, 32) * 0.5
        psnr = calculate_psnr(x, x)
        assert psnr == float("inf") or psnr > 100


class TestSSIM:
    def test_identical_images_gives_ssim_one(self):
        x = torch.rand(1, 1, 64, 64)
        ssim = calculate_ssim(x, x)
        assert abs(ssim.item() - 1.0) < 1e-4, f"SSIM of identical images should be 1.0, got {ssim}"

    def test_random_images_ssim_less_than_identical(self):
        """SSIM of random images should be less than SSIM of identical images."""
        sr = torch.rand(2, 1, 64, 64)
        hr = torch.rand(2, 1, 64, 64)
        ssim_random = calculate_ssim(sr, hr)
        ssim_identical = calculate_ssim(hr, hr)
        assert ssim_random < ssim_identical, (
            f"Expected SSIM(random) < SSIM(identical), got {ssim_random:.4f} vs {ssim_identical:.4f}"
        )

    def test_zero_tensor_ssim(self):
        """All-zero images should not crash."""
        x = torch.zeros(1, 1, 32, 32)
        ssim = calculate_ssim(x, x)
        assert not torch.isnan(ssim)

    def test_output_is_tensor_scalar(self):
        sr = torch.rand(2, 1, 32, 32)
        hr = torch.rand(2, 1, 32, 32)
        result = calculate_ssim(sr, hr)
        assert result.ndim == 0   # scalar tensor
