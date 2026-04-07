"""
src/models/base_model.py
=========================
Purpose:
    Abstract base class for all super-resolution models in this project.
    Enforces a consistent interface for weight initialisation, checkpointing,
    and parameter counting so every concrete model (SRCNN, U-Net, future GAN
    generators, etc.) can be managed the same way by the training loop.

Usage:
    Do NOT instantiate BaseModel directly — subclass it:

        class MySRModel(BaseModel):
            def forward(self, x):
                ...   # concrete implementation

Design notes:
    • forward() is declared abstract (ABC-style) to enforce implementation.
    • Weight init uses Kaiming He initialisation for conv layers —
      appropriate for ReLU activations commonly used in SR networks.
    • Checkpoint format stores model state, architecture name, and epoch
      so resuming training is unambiguous.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class BaseModel(nn.Module, ABC):
    """
    Abstract base for all SWIR super-resolution models.

    Subclasses **must** implement :meth:`forward`.
    All other methods have default implementations that can be overridden.

    Attributes:
        model_name: Human-readable name used in checkpoint files.
    """

    # Override in each subclass for cleaner checkpoint filenames
    model_name: str = "base_model"

    def __init__(self) -> None:
        super().__init__()

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass — must be implemented by every concrete model.

        Args:
            x: Input tensor of shape (B, C_in, H, W).

        Returns:
            Output tensor of shape (B, C_out, H_out, W_out).
        """

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def initialize_weights(self) -> None:
        """
        Initialise all Conv2d and ConvTranspose2d layers with Kaiming He
        (fan-out) initialisation and zero-bias, and all BatchNorm2d layers
        with weight=1, bias=0.

        Called automatically at the end of each subclass __init__ via
        :meth:`_init_weights`.  Can be overridden if a model needs a
        different init strategy (e.g. orthogonal init for recurrent paths).
        """
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        logger.debug("%s: weights initialised (Kaiming He).", self.model_name)

    # ------------------------------------------------------------------
    # Checkpoint I/O
    # ------------------------------------------------------------------

    def save_checkpoint(
        self,
        path: str | Path,
        epoch: int = 0,
        optimizer_state: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Save model state dict (and optional optimizer state) to disk.

        Checkpoint format::

            {
                "model_name":     str,
                "epoch":          int,
                "model_state":    OrderedDict,   # model.state_dict()
                "optimizer_state": dict | None,
                **extra,                          # any additional metadata
            }

        Args:
            path:            Destination ``.pth`` file path.
            epoch:           Current training epoch (recorded for resume).
            optimizer_state: Optimizer state dict to include (optional).
            extra:           Any additional key-value pairs to embed in the
                             checkpoint (e.g. ``{"val_psnr": 32.1}``).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload: Dict[str, Any] = {
            "model_name":      self.model_name,
            "epoch":           epoch,
            "model_state":     self.state_dict(),
            "optimizer_state": optimizer_state,
        }
        if extra:
            payload.update(extra)

        torch.save(payload, path)
        logger.info(
            "Checkpoint saved → %s  (epoch=%d, model=%s)",
            path, epoch, self.model_name,
        )

    def load_checkpoint(
        self,
        path: str | Path,
        strict: bool = True,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        Load model weights from a checkpoint file.

        Only the ``model_state`` key is restored into ``self``.
        The full checkpoint dict is returned so the caller can read
        ``epoch``, ``optimizer_state``, etc. for training resumption.

        Args:
            path:   Path to the ``.pth`` checkpoint file.
            strict: Passed to ``load_state_dict`` (default: True).
                    Set False if loading a checkpoint from a similar but
                    not identical architecture.
            device: Map location (default: same device the model is on).

        Returns:
            The full checkpoint dict.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        map_location = device or next(self.parameters()).device
        ckpt = torch.load(path, map_location=map_location)

        self.load_state_dict(ckpt["model_state"], strict=strict)
        logger.info(
            "Checkpoint loaded ← %s  (epoch=%d, model=%s)",
            path, ckpt.get("epoch", "?"), ckpt.get("model_name", "?"),
        )
        return ckpt

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def count_parameters(self, trainable_only: bool = True) -> int:
        """
        Count the number of (trainable) parameters.

        Args:
            trainable_only: If True (default), count only parameters with
                            ``requires_grad=True``.

        Returns:
            Total parameter count.
        """
        return sum(
            p.numel()
            for p in self.parameters()
            if (not trainable_only or p.requires_grad)
        )

    def __repr__(self) -> str:
        base  = super().__repr__()
        total = self.count_parameters()
        return f"{base}\n» Trainable parameters: {total:,}"
