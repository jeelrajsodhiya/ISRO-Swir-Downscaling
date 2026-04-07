"""
src/training/loss.py
--------------------
Defines training loss functions for Super-Resolution.
Combines L1 Loss and structural similarity (SSIM) Loss to ensure both
pixel-wise correctness and high-frequency structural fidelity.
"""

from typing import Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import calculate_ssim


class SSIMLoss(nn.Module):
    """
    SSIM Loss function. Since SSIM measures similarity (higher is better, max 1), 
    the loss is defined as (1 - SSIM).
    """

    def __init__(self, window_size: int = 11, max_val: float = 1.0):
        super().__init__()
        self.window_size = window_size
        self.max_val = max_val

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            pred: Predicted tensor of shape (B, C, H, W).
            target: Ground truth tensor of shape (B, C, H, W).
            
        Returns:
            Scalar SSIM loss.
        """
        ssim_val = calculate_ssim(pred, target, window_size=self.window_size, max_val=self.max_val)
        return 1.0 - ssim_val


class CombinedLoss(nn.Module):
    """
    Combined loss function merging L1 (MAE) and SSIM losses.
    
    total_loss = l1_weight * L1(pred, target) + ssim_weight * SSIMLoss(pred, target)
    """

    def __init__(self, l1_weight: float = 1.0, ssim_weight: float = 1.0):
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.l1_loss = nn.L1Loss()
        self.ssim_loss = SSIMLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Forward pass summing the constituent losses.
        """
        loss_l1 = self.l1_loss(pred, target)
        loss_ssim = self.ssim_loss(pred, target)
        return (self.l1_weight * loss_l1) + (self.ssim_weight * loss_ssim)


def build_loss(cfg: Any) -> nn.Module:
    """
    Build the loss function based on the provided configuration.
    
    Example config:
        loss:
          l1_weight: 1.0
          ssim_weight: 0.5
    """
    # Assuming config allows accessing .loss.l1_weight, etc.
    if hasattr(cfg, "loss"):
        l1_weight = getattr(cfg.loss, "l1_weight", 1.0)
        ssim_weight = getattr(cfg.loss, "ssim_weight", 1.0)
    else:
        l1_weight = 1.0
        ssim_weight = 1.0

    return CombinedLoss(l1_weight=l1_weight, ssim_weight=ssim_weight)
