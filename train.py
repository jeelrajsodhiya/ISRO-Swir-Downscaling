"""
train.py — Main entry point for SWIR super-resolution training.
================================================================
Usage:
    python train.py                          # use default config
    python train.py --config configs/config.yaml
    python train.py --config configs/config.yaml model.name=unet
    python train.py --resume outputs/checkpoints/best.pth

Steps performed:
    1. Load config
    2. Set random seed
    3. Initialise model, optimizer, scheduler, and loss
    4. Build train / val DataLoaders
    5. Run Trainer.fit()
"""

import argparse
import logging
from pathlib import Path

import torch

from src.data.dataset import get_dataloader
from src.models import build_model
from src.training.loss import build_loss
from src.training.trainer import Trainer
from src.utils.checkpoint import load_checkpoint
from src.utils.config_loader import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a SWIR super-resolution model."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a checkpoint .pth file to resume training from.",
    )
    return parser.parse_args()


def build_optimizer(model: torch.nn.Module, cfg) -> torch.optim.Optimizer:
    """Instantiate Adam optimizer from config."""
    return torch.optim.Adam(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )


def build_scheduler(optimizer: torch.optim.Optimizer, cfg):
    """Instantiate LR scheduler from config."""
    name = cfg.training.scheduler.lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.training.epochs
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=cfg.training.lr_step_size,
            gamma=cfg.training.lr_gamma,
        )
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")
    return None  # No scheduling


def main() -> None:
    args = parse_args()

    # ── 1. Config ────────────────────────────────────────────────────────
    cfg = load_config(args.config)
    log = get_logger(
        __name__,
        log_file=Path(cfg.paths.log_dir) / "train.log",
    )
    log.info("Loaded config from %s", args.config)

    # ── 2. Reproducibility ───────────────────────────────────────────────
    set_seed(cfg.training.seed)

    # ── 3. Device ────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Training on device: %s", device)

    # ── 4. Model ─────────────────────────────────────────────────────────
    model = build_model(cfg.model.name, cfg)
    log.info(
        "Model: %s | Parameters: %s",
        cfg.model.name,
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
    )

    # ── 5. Optimizer & Scheduler ─────────────────────────────────────────
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    criterion = build_loss(cfg)

    # ── 6. Resume from checkpoint (optional) ─────────────────────────────
    if args.resume:
        log.info("Resuming from checkpoint: %s", args.resume)
        load_checkpoint(args.resume, model, optimizer, device)

    # ── 7. DataLoaders ───────────────────────────────────────────────────
    patch_dir = Path(cfg.paths.patch_dir)
    train_loader = get_dataloader(
        h5_path=patch_dir / "train.h5",
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )
    val_loader = get_dataloader(
        h5_path=patch_dir / "val.h5",
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )

    # ── 8. Train ─────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
