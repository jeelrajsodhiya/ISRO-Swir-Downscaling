"""
src/visualization/plot_results.py
-----------------------------------
Purpose:
    Create and save comparison figures (LR | SR | HR) and training
    curves (loss, PSNR) for qualitative and quantitative analysis.
"""

import logging
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe on headless Windows/Linux
import matplotlib.pyplot as plt
import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image comparison
# ---------------------------------------------------------------------------

def plot_comparison(
    lr: torch.Tensor,
    sr: torch.Tensor,
    hr: torch.Tensor,
    save_path: Optional[Path] = None,
    title: str = "Super-Resolution Comparison",
) -> None:
    """
    Display a 3-panel figure: Low-Res | Super-Res | High-Res.

    Args:
        lr:        LR input tensor  (1, H, W) or (H, W).
        sr:        SR output tensor (1, H, W) or (H, W).
        hr:        HR target tensor (1, H, W) or (H, W).
        save_path: If given, save figure to this path instead of showing.
        title:     Figure title.
    """
    def _to_np(t: torch.Tensor) -> np.ndarray:
        """Convert (C, H, W) or (H, W) tensor to (H, W) uint8 array."""
        t = t.detach().cpu().float()
        if t.ndim == 3:
            t = t[0]  # take first channel
        arr = (t.numpy() * 255).clip(0, 255).astype(np.uint8)
        return arr

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(title, fontsize=14)

    panels = [
        (lr, "Low Resolution (Input)"),
        (sr, "Super Resolution (Predicted)"),
        (hr, "High Resolution (Ground Truth)"),
    ]

    for ax, (tensor, label) in zip(axes, panels):
        ax.imshow(_to_np(tensor), cmap="gray", interpolation="nearest")
        ax.set_title(label, fontsize=10)
        ax.axis("off")

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved comparison figure → %s", save_path)
        plt.close(fig)
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    train_losses: List[float],
    val_psnrs: List[float],
    save_path: Optional[Path] = None,
) -> None:
    """
    Plot training loss and validation PSNR side-by-side.

    Args:
        train_losses: List of per-epoch training losses.
        val_psnrs:    List of per-epoch validation PSNR values (dB).
        save_path:    If given, save figure; otherwise display.
    """
    epochs = range(1, len(train_losses) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_losses, "b-o", markersize=4, label="Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_psnrs, "r-o", markersize=4, label="Val PSNR")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("Validation PSNR")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved training curves → %s", save_path)
        plt.close(fig)
    else:
        plt.show()
