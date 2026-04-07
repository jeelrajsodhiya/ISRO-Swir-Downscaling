"""
src/utils/checkpoint.py
------------------------
Purpose:
    Save and load model checkpoints in a consistent format.
    Stores model state, optimizer state, epoch, and best metric.
"""

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metric: float,
    checkpoint_dir: str | Path,
    filename: str = "best.pth",
) -> None:
    """
    Save a training checkpoint to disk.

    Args:
        model:           Model whose state dict to save.
        optimizer:       Optimizer whose state dict to save.
        epoch:           Current epoch (0-based).
        metric:          Validation metric to record (e.g., PSNR).
        checkpoint_dir:  Directory where checkpoints are stored.
        filename:        Output filename (e.g., 'best.pth', 'epoch_10.pth').
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metric": metric,
    }

    path = checkpoint_dir / filename
    torch.save(state, path)
    logger.info("Saved checkpoint → %s  (epoch=%d, metric=%.4f)", path, epoch, metric)


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Load a checkpoint and restore model (and optionally optimizer) state.

    Args:
        checkpoint_path: Path to the .pth checkpoint file.
        model:           Model to restore state into (in-place).
        optimizer:       If given, restore optimizer state too.
        device:          Target device (uses CPU as fallback).

    Returns:
        The raw checkpoint dict (contains 'epoch' and 'metric').
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    map_location = device or torch.device("cpu")
    state = torch.load(checkpoint_path, map_location=map_location)

    model.load_state_dict(state["model_state"])
    logger.info(
        "Loaded model from %s  (epoch=%d, metric=%.4f)",
        checkpoint_path, state.get("epoch", 0), state.get("metric", state.get("val_psnr", 0.0)),
    )

    if optimizer is not None and "optimizer_state" in state:
        optimizer.load_state_dict(state["optimizer_state"])
        logger.info("Restored optimizer state.")

    return state
