"""
src/training/trainer.py
-----------------------
Stateful Trainer class wrapping the engine, model, dataloaders, 
and coordinating the overall training cycle, including checkpointing and logging.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .engine import train_one_epoch, validate
from src.utils.checkpoint import save_checkpoint, load_checkpoint
from src.visualization.plot_results import plot_training_curves

logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer orchestrates the training setup, loop over epochs, saving outputs, and logging.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        loss_fn: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: Any,
        device: torch.device,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device
        
        self.epochs = cfg.training.epochs
        self.gradient_clip = cfg.training.gradient_clip
        self.use_amp = getattr(cfg.training, "amp", False)
        
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        
        # Logging & Checkpointing Setup
        self.checkpoint_dir = Path(getattr(cfg.paths, "checkpoint_dir", "outputs/checkpoints"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_dir = Path(getattr(cfg.paths, "log_dir", "outputs/logs"))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir)) if getattr(cfg.logging, "use_tensorboard", False) else None

        self.results_dir = Path(getattr(cfg.paths, "results_dir", "outputs/results"))
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.start_epoch = 1
        self.best_psnr = -1.0

        # History for training-curve plots
        self._train_losses: List[float] = []
        self._val_psnrs: List[float] = []
        self._val_ssims: List[float] = []

    def fit(self):
        """
        Execute the full training process across epochs.
        """
        logger.info(f"Starting training for {self.epochs} epochs on {self.device}.")
        
        for epoch in range(self.start_epoch, self.epochs + 1):
            logger.info(f"=== Epoch {epoch}/{self.epochs} ===")
            
            # --- Train Phase ---
            train_loss = train_one_epoch(
                model=self.model,
                dataloader=self.train_loader,
                optimizer=self.optimizer,
                loss_fn=self.loss_fn,
                device=self.device,
                scaler=self.scaler,
                gradient_clip=self.gradient_clip
            )
            
            if self.scheduler is not None:
                self.scheduler.step()
                current_lr = self.scheduler.get_last_lr()[0]
            else:
                current_lr = self.optimizer.param_groups[0]["lr"]

            # --- Validation Phase ---
            val_metrics = validate(
                model=self.model,
                dataloader=self.val_loader,
                loss_fn=self.loss_fn,
                device=self.device
            )
            val_loss = val_metrics["loss"]
            val_psnr = val_metrics["psnr"]
            val_ssim = val_metrics["ssim"]

            # --- Logging ---
            logger.info(f"Train Loss: {train_loss:.4f} | LR: {current_lr:.6f}")
            logger.info(f"Val Loss:   {val_loss:.4f} | PSNR: {val_psnr:.2f} | SSIM: {val_ssim:.4f}")
            
            if self.writer:
                self.writer.add_scalar("Train/Loss", train_loss, epoch)
                self.writer.add_scalar("Val/Loss", val_loss, epoch)
                self.writer.add_scalar("Val/PSNR", val_psnr, epoch)
                self.writer.add_scalar("Val/SSIM", val_ssim, epoch)
                self.writer.add_scalar("HyperParams/LearningRate", current_lr, epoch)

            # --- History ---
            self._train_losses.append(train_loss)
            self._val_psnrs.append(val_psnr)
            self._val_ssims.append(val_ssim)

            # --- Checkpointing ---
            self.save_checkpoint(epoch, val_psnr, val_ssim)

        if self.writer:
            self.writer.close()

        # --- Save training curves ---
        try:
            curve_path = self.results_dir / "training_curves.png"
            plot_training_curves(
                train_losses=self._train_losses,
                val_psnrs=self._val_psnrs,
                save_path=curve_path,
            )
            logger.info("Training curves saved → %s", curve_path)
        except Exception as exc:
            logger.warning("Could not save training curves: %s", exc)

        logger.info("Training complete.")

    def save_checkpoint(self, epoch: int, psnr: float, ssim: float):
        """Save a checkpoint at the current epoch."""
        checkpoint_path = self.checkpoint_dir / "latest.pth"
        
        # Save latest using utility or base model capabilities
        if hasattr(self.model, "save_checkpoint"):
            # Native model saving (BaseModel implementations)
            self.model.save_checkpoint(
                checkpoint_path, 
                epoch=epoch, 
                optimizer_state=self.optimizer.state_dict(),
                extra={"val_psnr": psnr, "val_ssim": ssim}
            )
        else:
            # Fallback utility saving (match checkpoint.py signature)
            save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                metric=psnr,
                checkpoint_dir=self.checkpoint_dir,
                filename="latest.pth",
            )

        # Check for best PSNR
        if psnr > self.best_psnr:
            self.best_psnr = psnr
            best_path = self.checkpoint_dir / "best.pth"
            logger.info(f"New best PSNR achieved: {psnr:.2f}. Saving best model...")
            if hasattr(self.model, "save_checkpoint"):
                self.model.save_checkpoint(
                    best_path, 
                    epoch=epoch, 
                    optimizer_state=self.optimizer.state_dict(),
                    extra={"val_psnr": psnr, "val_ssim": ssim}
                )
            else:
                save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    metric=psnr,
                    checkpoint_dir=self.checkpoint_dir,
                    filename="best.pth",
                )

    def load_checkpoint(self, path: str):
        """Restore training state from a checkpoint."""
        logger.info(f"Loading checkpoint from {path}")
        if hasattr(self.model, "load_checkpoint"):
            ckpt = self.model.load_checkpoint(path, device=self.device)
            if "optimizer_state" in ckpt and ckpt["optimizer_state"]:
                self.optimizer.load_state_dict(ckpt["optimizer_state"])
            if "epoch" in ckpt:
                self.start_epoch = ckpt["epoch"] + 1
        else:
            epoch = load_checkpoint(path, self.model, self.optimizer, self.device)
            self.start_epoch = epoch + 1
