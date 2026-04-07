"""
src/training/metrics.py
-----------------------
Evaluation metrics for super-resolution.
Implements batch-compatible PSNR and SSIM working directly on PyTorch Tensors.
"""

from typing import Tuple

import torch
import torch.nn.functional as F


def calculate_psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR) for a batch of images.
    
    Args:
        pred: Predicted tensor of shape (B, C, H, W).
        target: Ground truth tensor of shape (B, C, H, W).
        max_val: Maximum possible pixel value (e.g., 1.0 for normalized images).
        
    Returns:
        Scalar tensor containing the average PSNR over the batch.
    """
    mse = F.mse_loss(pred, target, reduction="none").view(pred.shape[0], -1).mean(1)
    # Handle the case where mse is 0
    psnr = torch.where(
        mse == 0,
        torch.tensor(float("inf"), device=pred.device),
        20 * torch.log10(max_val / torch.sqrt(mse))
    )
    return psnr.mean()


def _fspecial_gauss_1d(size: int, sigma: float, device: torch.device) -> torch.Tensor:
    """Create 1D Gaussian kernel."""
    coords = torch.arange(size, dtype=torch.float32, device=device)
    coords -= size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g /= g.sum()
    return g.view(1, 1, -1, 1)


def calculate_ssim(
    pred: torch.Tensor, 
    target: torch.Tensor, 
    window_size: int = 11, 
    sigma: float = 1.5, 
    max_val: float = 1.0
) -> torch.Tensor:
    """
    Calculate Structural Similarity Index (SSIM) for a batch of images natively in PyTorch.
    
    Args:
        pred: Predicted tensor of shape (B, C, H, W).
        target: Ground truth tensor of shape (B, C, H, W).
        window_size: Size of the gaussian filter.
        sigma: Standard deviation of the gaussian filter.
        max_val: Maximum possible pixel value.
        
    Returns:
        Scalar tensor containing the average SSIM over the batch.
    """
    device = pred.device
    channel = pred.shape[1]
    
    # 1D Gaussian kernel
    kernel_1d = _fspecial_gauss_1d(window_size, sigma, device)
    
    # 2D kernel via 1D cross-multiplication
    kernel_2d = kernel_1d.transpose(2, 3) @ kernel_1d
    kernel_2d = kernel_2d.expand(channel, 1, window_size, window_size)

    # Padding needed to keep spatial dimensions constant
    padding = window_size // 2

    # Averages
    mu1 = F.conv2d(pred, kernel_2d, padding=padding, groups=channel)
    mu2 = F.conv2d(target, kernel_2d, padding=padding, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    # Variances / Covariances
    sigma1_sq = F.conv2d(pred * pred, kernel_2d, padding=padding, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel_2d, padding=padding, groups=channel) - mu2_sq
    sigma12 = F.conv2d(pred * target, kernel_2d, padding=padding, groups=channel) - mu1_mu2

    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    # Clamp to valid SSIM range to prevent floating-point overshoot
    ssim_map = ssim_map.clamp(-1.0, 1.0)
    return ssim_map.mean()
