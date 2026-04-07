"""
train_gan.py — GAN-based SWIR super-resolution training entry point.
======================================================================
Usage:
    python train_gan.py                          # ESRGAN with defaults
    python train_gan.py --config configs/config.yaml
    python train_gan.py --pretrain-epochs 10     # warm-start G with pixel loss first
    python train_gan.py --resume-g outputs/checkpoints/gan_best_G.pth
    python train_gan.py --resume-d outputs/checkpoints/gan_latest_D.pth

Config additions for GAN (add to configs/config.yaml):
    gan:
      g_lr: 1.0e-4
      d_lr: 1.0e-4
      lambda_adversarial: 0.005
      lambda_pixel: 0.01
      lambda_perceptual: 1.0
      d_update_freq: 1
      pretrain_epochs: 5
"""

import argparse
import logging
from pathlib import Path

import torch

from src.data.dataset import get_dataloader
from src.models.esrgan import ESRGANGenerator, ESRGANDiscriminator
from src.training.gan_trainer import GANTrainer
from src.utils.config_loader import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GAN-based SWIR super-resolution training (ESRGAN).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config",  default="configs/config.yaml")
    parser.add_argument("--resume-g", default=None, help="Resume G from checkpoint.")
    parser.add_argument("--resume-d", default=None, help="Resume D from checkpoint.")
    parser.add_argument(
        "--pretrain-epochs", type=int, default=None,
        help="Override pretrain_epochs from config."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg  = load_config(args.config)
    log  = get_logger(__name__, log_file=Path(cfg.paths.log_dir) / "train_gan.log")

    set_seed(cfg.training.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("GAN training on device: %s", device)

    # ── Override pretrain epochs from CLI ────────────────────────────────
    if args.pretrain_epochs is not None:
        from omegaconf import OmegaConf
        if not hasattr(cfg, "gan"):
            OmegaConf.update(cfg, "gan", {}, merge=True)
        OmegaConf.update(cfg, "gan.pretrain_epochs", args.pretrain_epochs, merge=True)

    # ── Build Generator & Discriminator ──────────────────────────────────
    generator     = ESRGANGenerator(
        in_channels=cfg.model.in_channels,
        out_channels=cfg.model.out_channels,
        scale_factor=cfg.data.scale_factor,
    )
    discriminator = ESRGANDiscriminator(in_channels=cfg.model.out_channels)

    log.info(
        "Generator params: %s | Discriminator params: %s",
        f"{sum(p.numel() for p in generator.parameters()):,}",
        f"{sum(p.numel() for p in discriminator.parameters()):,}",
    )

    # ── Resume from checkpoint ──────────────────────────────────────────
    if args.resume_g:
        log.info("Resuming G from %s", args.resume_g)
        generator.load_checkpoint(args.resume_g, device=device)
    if args.resume_d:
        log.info("Resuming D from %s", args.resume_d)
        ckpt = torch.load(args.resume_d, map_location=device)
        discriminator.load_state_dict(ckpt["model_state"])

    # ── DataLoaders ──────────────────────────────────────────────────────
    patch_dir = Path(cfg.paths.patch_dir)
    train_loader = get_dataloader(
        patch_dir / "train.h5",
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )
    val_loader = get_dataloader(
        patch_dir / "val.h5",
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )

    # ── Train ────────────────────────────────────────────────────────────
    trainer = GANTrainer(
        generator=generator,
        discriminator=discriminator,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
    )
    trainer.fit()

    log.info("GAN training complete.")


if __name__ == "__main__":
    main()
