"""
src/evaluation/metrics.py
--------------------------
Shim that re-exports metric functions from src.training.metrics
so that scripts can import from either location.

    from src.evaluation.metrics import calculate_psnr, calculate_ssim
"""

from src.training.metrics import (   # noqa: F401
    calculate_psnr,
    calculate_ssim,
)

__all__ = ["calculate_psnr", "calculate_ssim"]
