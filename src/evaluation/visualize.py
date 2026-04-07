"""
src/evaluation/visualize.py
---------------------------
Routines for visualizing super-resolution model inputs and outputs,
including error maps displaying divergence from ground truth.
"""

from typing import Dict, Optional, Tuple, Union
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Safely converts a PyTorch single-image tensor to a 2D numpy array."""
    if tensor.dim() == 4:
        tensor = tensor[0, 0]  # Take first item in batch, first channel
    elif tensor.dim() == 3:
        tensor = tensor[0]
    return tensor.detach().cpu().numpy().astype(np.float32)


def generate_error_map(sr: np.ndarray, hr: np.ndarray) -> np.ndarray:
    """Computes absolute error bounds between prediction and actual."""
    return np.abs(sr - hr)


def show_sr_comparison(
    lr: torch.Tensor,
    sr: torch.Tensor,
    hr: torch.Tensor,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True
) -> None:
    """
    Displays (or saves) a 4-panel comparison: LR, SR, HR, Error Map.
    """
    lr_np = _to_numpy(lr)
    sr_np = _to_numpy(sr)
    hr_np = _to_numpy(hr)
    error_np = generate_error_map(sr_np, hr_np)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # 1. LR image
    axes[0].imshow(lr_np, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Low Resolution (LR)")
    axes[0].axis("off")

    # 2. SR image
    axes[1].imshow(sr_np, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Super Resolution (SR)")
    axes[1].axis("off")

    # 3. HR (Ground Truth)
    axes[2].imshow(hr_np, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("High Resolution (HR)")
    axes[2].axis("off")

    # 4. Error Map
    im = axes[3].imshow(error_np, cmap="inferno", vmin=0, vmax=0.2)
    axes[3].set_title("Absolute Error |SR - HR|")
    axes[3].axis("off")
    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    plt.tight_layout()

    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, bbox_inches="tight", dpi=150)

    if show:
        plt.show()
    plt.close(fig)


def compare_multiple_outputs(
    lr: torch.Tensor,
    outputs_dict: Dict[str, torch.Tensor],
    hr: Optional[torch.Tensor] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True
) -> None:
    """
    Compare outputs of multiple models visually.
    Example output grid: LR | Model 1 | Model 2 | ... | HR
    """
    num_panels = 1 + len(outputs_dict) + (1 if hr is not None else 0)
    
    fig, axes = plt.subplots(1, num_panels, figsize=(5 * num_panels, 5))
    if num_panels == 1:
        axes = [axes]  # Make subscriptable

    # LR
    axes[0].imshow(_to_numpy(lr), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Low Resolution")
    axes[0].axis("off")

    # Models
    idx = 1
    for name, sr_tensor in outputs_dict.items():
        axes[idx].imshow(_to_numpy(sr_tensor), cmap="gray", vmin=0, vmax=1)
        axes[idx].set_title(f"SR: {name.upper()}")
        axes[idx].axis("off")
        idx += 1

    # HR (Optional)
    if hr is not None:
        axes[idx].imshow(_to_numpy(hr), cmap="gray", vmin=0, vmax=1)
        axes[idx].set_title("Ground Truth (HR)")
        axes[idx].axis("off")

    plt.tight_layout()

    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, bbox_inches="tight", dpi=150)

    if show:
        plt.show()
    plt.close(fig)

def save_visual_results(output_dir: Union[str, Path], lr: torch.Tensor, sr: torch.Tensor, hr: torch.Tensor, filename: str):
    """Convenience function strictly saving the visual summary to an output directory."""
    out_path = Path(output_dir) / filename
    show_sr_comparison(lr, sr, hr, save_path=out_path, show=False)
