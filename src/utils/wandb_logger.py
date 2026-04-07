"""
src/utils/wandb_logger.py
--------------------------
Weights & Biases (wandb) integration for experiment tracking.

Provides a drop-in logger that wraps wandb with a clean interface
that degrades gracefully if wandb is not installed / not configured.

Features:
  - Automatic run initialisation from OmegaConf config
  - Log scalar metrics, images, model checkpoints, config as artifact
  - Context manager support for clean shutdown
  - Zero-change fallback when W&B is unavailable

Setup:
    pip install wandb
    wandb login                    # one-time browser login
    Set logging.use_wandb: true in configs/config.yaml

Config:
    logging:
      use_wandb: true
      wandb_project: "swir-super-resolution"
      wandb_entity: "your-team"          # optional
      wandb_run_name: null               # null = auto-generated
      wandb_tags: ["srcnn", "swir"]      # optional
      wandb_notes: "Baseline SRCNN run"  # optional

Usage:
    from src.utils.wandb_logger import WandbLogger

    with WandbLogger(cfg, model) as wlog:
        for epoch in range(epochs):
            ...
            wlog.log({"train/loss": loss, "val/psnr": psnr}, step=epoch)
            wlog.log_image("val/comparison", comparison_img, step=epoch)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Lazy import guard
_WANDB_AVAILABLE = False
try:
    import wandb  # type: ignore
    _WANDB_AVAILABLE = True
except ImportError:
    pass


class WandbLogger:
    """
    Thin wrapper around wandb for experiment tracking.

    Degrades gracefully if wandb is not installed or ``use_wandb``
    is False in the config — all method calls become no-ops.

    Args:
        cfg:   OmegaConf DictConfig containing training and logging config.
        model: PyTorch model to optionally watch for gradient histograms.

    Usage (context manager — recommended)::

        with WandbLogger(cfg, model) as wlog:
            wlog.log({"train/loss": 0.1}, step=1)

    Usage (manual)::

        wlog = WandbLogger(cfg, model)
        wlog.log({"train/loss": 0.1}, step=1)
        wlog.finish()
    """

    def __init__(
        self,
        cfg: Any,
        model: Optional[torch.nn.Module] = None,
    ) -> None:
        lcfg = getattr(cfg, "logging", None)
        self._enabled = (
            _WANDB_AVAILABLE
            and lcfg is not None
            and bool(getattr(lcfg, "use_wandb", False))
        )

        if not self._enabled:
            if not _WANDB_AVAILABLE:
                logger.info("wandb not installed — W&B logging disabled.")
            else:
                logger.info("use_wandb=false — W&B logging disabled.")
            return

        # Flatten OmegaConf to plain dict for wandb.config
        try:
            from omegaconf import OmegaConf
            config_dict = OmegaConf.to_container(cfg, resolve=True)
        except Exception:
            config_dict = {}

        run_name = getattr(lcfg, "wandb_run_name", None)
        tags     = list(getattr(lcfg, "wandb_tags",  []))
        notes    = getattr(lcfg, "wandb_notes", None)
        entity   = getattr(lcfg, "wandb_entity", None)
        project  = getattr(lcfg, "wandb_project", "swir-super-resolution")

        self._run = wandb.init(
            project=project,
            entity=entity   or None,
            name=run_name   or None,
            tags=tags       or None,
            notes=notes     or None,
            config=config_dict,
            reinit=True,
        )

        # Watch model for gradient / parameter histograms
        if model is not None:
            wandb.watch(model, log="gradients", log_freq=100)

        logger.info(
            "W&B run initialised: %s/%s (id=%s)",
            project, self._run.name, self._run.id,
        )

    # ── Context manager ───────────────────────────────────────────────────

    def __enter__(self) -> "WandbLogger":
        return self

    def __exit__(self, *args: Any) -> None:
        self.finish()

    # ── Logging API ───────────────────────────────────────────────────────

    def log(
        self,
        metrics: Dict[str, Any],
        step: Optional[int] = None,
    ) -> None:
        """
        Log a dict of scalar metrics.

        Args:
            metrics: ``{"train/loss": 0.05, "val/psnr": 32.1, ...}``
            step:    Global step / epoch number.
        """
        if not self._enabled:
            return
        wandb.log(metrics, step=step)

    def log_image(
        self,
        key: str,
        image: "np.ndarray | torch.Tensor",
        step: Optional[int] = None,
        caption: str = "",
    ) -> None:
        """
        Log a single image (numpy uint8 HWC or torch CHW float).

        Args:
            key:     Panel name in the W&B dashboard.
            image:   Image array or tensor.
            step:    Global step.
            caption: Optional caption string.
        """
        if not self._enabled:
            return

        if isinstance(image, torch.Tensor):
            img = image.detach().cpu()
            if img.ndim == 3 and img.shape[0] in (1, 3):
                img = img.permute(1, 2, 0)         # CHW → HWC
            img = (img.numpy() * 255).clip(0, 255).astype(np.uint8)
            if img.ndim == 3 and img.shape[-1] == 1:
                img = img[..., 0]                   # (H,W,1) → (H,W)
        else:
            img = image

        wandb.log({key: wandb.Image(img, caption=caption)}, step=step)

    def log_comparison(
        self,
        lr: torch.Tensor,
        sr: torch.Tensor,
        hr: torch.Tensor,
        step: Optional[int] = None,
        max_samples: int = 4,
    ) -> None:
        """
        Log a side-by-side LR | SR | HR comparison panel.

        Only the first ``max_samples`` images in the batch are logged.

        Args:
            lr, sr, hr:  (B, 1, H, W) tensors in [0, 1].
            step:        Global step.
            max_samples: Images to log per call.
        """
        if not self._enabled:
            return

        images = []
        for i in range(min(max_samples, lr.shape[0])):
            for tensor, label in [(lr[i], "LR"), (sr[i], "SR"), (hr[i], "HR")]:
                arr = tensor.squeeze().detach().cpu().numpy()
                arr = (arr * 255).clip(0, 255).astype(np.uint8)
                images.append(wandb.Image(arr, caption=label))

        wandb.log({"comparison": images}, step=step)

    def log_checkpoint(
        self,
        checkpoint_path: str | Path,
        name: str = "best_model",
        artifact_type: str = "model",
    ) -> None:
        """
        Upload a checkpoint file as a W&B artifact.

        Args:
            checkpoint_path: Path to .pth file.
            name:            Artifact name in W&B.
            artifact_type:   Artifact type tag.
        """
        if not self._enabled:
            return

        path = Path(checkpoint_path)
        if not path.exists():
            logger.warning("Checkpoint not found, skipping W&B artifact: %s", path)
            return

        artifact = wandb.Artifact(name=name, type=artifact_type)
        artifact.add_file(str(path))
        self._run.log_artifact(artifact)
        logger.info("Uploaded checkpoint artifact to W&B: %s", name)

    def log_config_file(self, config_path: str | Path) -> None:
        """
        Upload the config YAML as a W&B artifact for full reproducibility.

        Args:
            config_path: Path to config.yaml.
        """
        if not self._enabled:
            return

        path = Path(config_path)
        artifact = wandb.Artifact(name="config", type="config")
        artifact.add_file(str(path))
        self._run.log_artifact(artifact)

    def watch(
        self,
        model: torch.nn.Module,
        log: str = "gradients",
        log_freq: int = 100,
    ) -> None:
        """
        Watch model parameters and gradients.

        Args:
            model:    PyTorch model.
            log:      "gradients" | "parameters" | "all".
            log_freq: Log every N steps.
        """
        if not self._enabled:
            return
        wandb.watch(model, log=log, log_freq=log_freq)

    def finish(self) -> None:
        """Close the W&B run cleanly."""
        if not self._enabled:
            return
        wandb.finish()
        logger.info("W&B run finished.")

    @property
    def run_url(self) -> Optional[str]:
        """Return the W&B dashboard URL for this run, or None."""
        if not self._enabled:
            return None
        return getattr(self._run, "url", None)
