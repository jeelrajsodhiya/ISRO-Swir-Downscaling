"""
src/training/gan_trainer.py
-----------------------------
GAN-based super-resolution training loop.

Supports:
  • ESRGAN adversarial training (Generator + Discriminator)
  • Relativistic average GAN (RaGAN) loss — standard in ESRGAN
  • Perceptual loss on generator output
  • Gradient penalty (optional, for training stability)
  • Alternating G / D update steps

Usage:
    python train_gan.py                      # default config
    python train_gan.py --config configs/config.yaml

Config section (in config.yaml):
    gan:
      g_lr: 1.0e-4
      d_lr: 1.0e-4
      lambda_adversarial: 0.005
      lambda_pixel: 0.01
      lambda_perceptual: 1.0
      d_update_freq: 1        # update D every N generator steps
      pretrain_epochs: 0      # warm-start generator with pixel loss before GAN
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.models.esrgan import ESRGANGenerator, ESRGANDiscriminator
from src.training.perceptual_loss import PerceptualLoss
from src.utils.checkpoint import save_checkpoint, load_checkpoint
from src.visualization.plot_results import plot_training_curves

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GAN Loss Functions
# ---------------------------------------------------------------------------

class RelativisticAverageGANLoss(nn.Module):
    """
    Relativistic average GAN (RaGAN) loss.

    Instead of asking "is this real?", RaGAN asks "is this more real than average fake?"
    This leads to sharper textures and more stable training.

    Reference: Jolicoeur-Martineau 2018 (arXiv:1807.00734)
    """

    def __init__(self) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def generator_loss(
        self,
        real_logits: torch.Tensor,
        fake_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generator tries to fool discriminator relativistically.

        Real label = 1, Fake label = 0.
        G wants fake - avg(real) → 1 and real - avg(fake) → 0.
        """
        real_avg = real_logits.mean()
        fake_avg = fake_logits.mean()
        loss_fake = self.bce(fake_logits - real_avg, torch.ones_like(fake_logits))
        loss_real = self.bce(real_logits - fake_avg, torch.zeros_like(real_logits))
        return (loss_fake + loss_real) / 2

    def discriminator_loss(
        self,
        real_logits: torch.Tensor,
        fake_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Discriminator tries to correctly classify real/fake relativistically.
        """
        real_avg = real_logits.mean()
        fake_avg = fake_logits.mean()
        loss_real = self.bce(real_logits - fake_avg, torch.ones_like(real_logits))
        loss_fake = self.bce(fake_logits - real_avg, torch.zeros_like(fake_logits))
        return (loss_real + loss_fake) / 2


def gradient_penalty(
    discriminator: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    device: torch.device,
    lambda_gp: float = 10.0,
) -> torch.Tensor:
    """
    WGAN-GP gradient penalty for discriminator regularisation.

    Args:
        discriminator: D network.
        real:          Real HR batch (B, C, H, W).
        fake:          Fake SR batch (B, C, H, W) — detached.
        device:        Torch device.
        lambda_gp:     Penalty weight.

    Returns:
        Scalar gradient penalty loss.
    """
    B = real.size(0)
    alpha = torch.rand(B, 1, 1, 1, device=device)
    interpolated = (alpha * real + (1 - alpha) * fake.detach()).requires_grad_(True)
    d_interp = discriminator(interpolated)

    gradients = torch.autograd.grad(
        outputs=d_interp,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
    )[0]
    gp = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return lambda_gp * gp


# ---------------------------------------------------------------------------
# GAN Trainer
# ---------------------------------------------------------------------------

class GANTrainer:
    """
    Adversarial training loop for ESRGAN-style super-resolution.

    Manages:
      - Generator (G) and Discriminator (D) optimisers
      - Alternating G / D updates
      - Perceptual + adversarial + pixel loss for G
      - RaGAN loss for D
      - Checkpoint saving (best PSNR for G, latest for D)
      - TensorBoard logging

    Args:
        generator:    ESRGANGenerator instance.
        discriminator: ESRGANDiscriminator instance.
        train_loader: Training DataLoader.
        val_loader:   Validation DataLoader (for G PSNR tracking).
        cfg:          OmegaConf config.
        device:       Torch device.
    """

    def __init__(
        self,
        generator:      ESRGANGenerator,
        discriminator:  ESRGANDiscriminator,
        train_loader:   DataLoader,
        val_loader:     DataLoader,
        cfg:            Any,
        device:         torch.device,
    ) -> None:
        self.G = generator.to(device)
        self.D = discriminator.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.cfg    = cfg
        self.device = device

        # ── GAN hyper-params from config ──────────────────────────────────
        gcfg = getattr(cfg, "gan", None)
        self.g_lr             = float(getattr(gcfg, "g_lr",             1e-4) if gcfg else 1e-4)
        self.d_lr             = float(getattr(gcfg, "d_lr",             1e-4) if gcfg else 1e-4)
        self.lambda_adv       = float(getattr(gcfg, "lambda_adversarial", 0.005) if gcfg else 0.005)
        self.lambda_pixel     = float(getattr(gcfg, "lambda_pixel",      0.01) if gcfg else 0.01)
        self.lambda_perc      = float(getattr(gcfg, "lambda_perceptual",  1.0) if gcfg else 1.0)
        self.d_update_freq    = int(getattr(gcfg, "d_update_freq",         1) if gcfg else 1)
        self.pretrain_epochs  = int(getattr(gcfg, "pretrain_epochs",       0) if gcfg else 0)
        self.epochs           = int(cfg.training.epochs)

        # ── Optimisers ────────────────────────────────────────────────────
        self.opt_G = torch.optim.Adam(
            self.G.parameters(), lr=self.g_lr, betas=(0.9, 0.999)
        )
        self.opt_D = torch.optim.Adam(
            self.D.parameters(), lr=self.d_lr, betas=(0.9, 0.999)
        )

        # ── Loss functions ────────────────────────────────────────────────
        self.gan_loss  = RelativisticAverageGANLoss()
        self.perc_loss = PerceptualLoss(
            layer_weights={"relu2_2": 1.0, "relu3_3": 0.5},
            pixel_weight=0.0,                           # pixel handled separately
            pretrained=True,
        ).to(device)
        self.pixel_loss = nn.L1Loss()

        # ── Directories ───────────────────────────────────────────────────
        self.ckpt_dir    = Path(getattr(cfg.paths, "checkpoint_dir", "outputs/checkpoints"))
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = Path(getattr(cfg.paths, "results_dir", "outputs/results"))
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir     = Path(getattr(cfg.paths, "log_dir", "outputs/logs"))
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.writer = (
            SummaryWriter(log_dir=str(self.log_dir))
            if getattr(getattr(cfg, "logging", None), "use_tensorboard", False)
            else None
        )

        self.best_psnr: float = -1.0
        self._g_losses: List[float] = []
        self._d_losses: List[float] = []

    # ── Training steps ────────────────────────────────────────────────────

    def _pretrain_step(self, lr: torch.Tensor, hr: torch.Tensor) -> float:
        """Pixel-only warm-start step (no adversarial component)."""
        self.opt_G.zero_grad()
        sr = self.G(lr)
        loss = self.pixel_loss(sr, hr)
        loss.backward()
        self.opt_G.step()
        return loss.item()

    def _train_discriminator(
        self,
        lr: torch.Tensor,
        hr: torch.Tensor,
    ) -> float:
        """One D update step."""
        self.opt_D.zero_grad()
        with torch.no_grad():
            sr = self.G(lr)

        real_logits = self.D(hr)
        fake_logits = self.D(sr.detach())
        d_loss = self.gan_loss.discriminator_loss(real_logits, fake_logits)
        d_loss.backward()
        self.opt_D.step()
        return d_loss.item()

    def _train_generator(
        self,
        lr: torch.Tensor,
        hr: torch.Tensor,
    ) -> float:
        """One G update step (pixel + perceptual + adversarial)."""
        self.opt_G.zero_grad()
        sr = self.G(lr)

        # Pixel loss
        loss_pixel = self.pixel_loss(sr, hr) * self.lambda_pixel

        # Perceptual loss
        loss_perc = self.perc_loss(sr, hr) * self.lambda_perc

        # Adversarial loss (RaGAN)
        real_logits = self.D(hr).detach()
        fake_logits = self.D(sr)
        loss_adv = self.gan_loss.generator_loss(real_logits, fake_logits) * self.lambda_adv

        g_loss = loss_pixel + loss_perc + loss_adv
        g_loss.backward()
        self.opt_G.step()
        return g_loss.item()

    # ── Validation ────────────────────────────────────────────────────────

    @torch.no_grad()
    def _validate(self) -> Dict[str, float]:
        from src.training.metrics import calculate_psnr, calculate_ssim
        self.G.eval()
        total_psnr = total_ssim = total_loss = 0.0
        n = len(self.val_loader)
        for lr, hr in self.val_loader:
            lr, hr = lr.to(self.device), hr.to(self.device)
            sr = torch.clamp(self.G(lr), 0.0, 1.0)
            total_loss += self.pixel_loss(sr, hr).item()
            total_psnr += calculate_psnr(sr, hr).item()
            total_ssim += calculate_ssim(sr, hr).item()
        self.G.train()
        return {"loss": total_loss / n, "psnr": total_psnr / n, "ssim": total_ssim / n}

    # ── Main loop ─────────────────────────────────────────────────────────

    def fit(self) -> None:
        """Run the full GAN training loop."""
        from tqdm import tqdm

        logger.info(
            "Starting GAN training: %d epochs (%d pre-train) on %s",
            self.epochs, self.pretrain_epochs, self.device,
        )

        for epoch in range(1, self.epochs + 1):
            pretrain = epoch <= self.pretrain_epochs
            mode_str = "Pre-train (pixel-only)" if pretrain else "GAN"
            logger.info("=== Epoch %d/%d [%s] ===", epoch, self.epochs, mode_str)

            g_losses, d_losses = [], []
            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

            for step, (lr, hr) in enumerate(pbar):
                lr = lr.to(self.device, non_blocking=True)
                hr = hr.to(self.device, non_blocking=True)

                if pretrain:
                    g_loss = self._pretrain_step(lr, hr)
                    d_loss = 0.0
                else:
                    # Update D every d_update_freq G steps
                    if step % self.d_update_freq == 0:
                        d_loss = self._train_discriminator(lr, hr)
                    else:
                        d_loss = d_losses[-1] if d_losses else 0.0
                    g_loss = self._train_generator(lr, hr)

                g_losses.append(g_loss)
                d_losses.append(d_loss)
                pbar.set_postfix({"G": f"{g_loss:.4f}", "D": f"{d_loss:.4f}"})

            avg_g = sum(g_losses) / len(g_losses)
            avg_d = sum(d_losses) / len(d_losses)
            self._g_losses.append(avg_g)
            self._d_losses.append(avg_d)

            # Validate
            metrics = self._validate()
            logger.info(
                "Val → Loss: %.4f | PSNR: %.2f dB | SSIM: %.4f",
                metrics["loss"], metrics["psnr"], metrics["ssim"],
            )

            # TensorBoard
            if self.writer:
                self.writer.add_scalar("GAN/G_Loss", avg_g, epoch)
                self.writer.add_scalar("GAN/D_Loss", avg_d, epoch)
                self.writer.add_scalar("Val/PSNR", metrics["psnr"], epoch)
                self.writer.add_scalar("Val/SSIM", metrics["ssim"], epoch)

            # Checkpoint G
            self.G.save_checkpoint(
                self.ckpt_dir / "gan_latest_G.pth",
                epoch=epoch,
                extra={"val_psnr": metrics["psnr"]},
            )
            # Checkpoint D
            torch.save(
                {"epoch": epoch, "model_state": self.D.state_dict()},
                self.ckpt_dir / "gan_latest_D.pth",
            )

            if metrics["psnr"] > self.best_psnr:
                self.best_psnr = metrics["psnr"]
                self.G.save_checkpoint(
                    self.ckpt_dir / "gan_best_G.pth",
                    epoch=epoch,
                    extra={"val_psnr": metrics["psnr"]},
                )
                logger.info("New best PSNR: %.2f dB", metrics["psnr"])

        if self.writer:
            self.writer.close()

        # Save GAN training curves
        try:
            plot_training_curves(
                train_losses=self._g_losses,
                val_psnrs=self._d_losses,    # reuse the 2-panel plot with D loss
                save_path=self.results_dir / "gan_training_curves.png",
            )
        except Exception as exc:
            logger.warning("Could not save GAN curves: %s", exc)

        logger.info("GAN training complete.")
