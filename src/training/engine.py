"""
src/training/engine.py
----------------------
Core training and validation steps for the super-resolution pipeline.
Contains pure functions that operate on one epoch at a time.
"""

from typing import Dict
import logging
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import calculate_psnr, calculate_ssim

logger = logging.getLogger(__name__)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler = None,
    gradient_clip: float = 0.0,
    sleep_per_batch: float = 0.0,
) -> float:
    """
    Execute one full training epoch.

    Args:
        model:           Super-resolution model.
        dataloader:      Training dataloader yielding (lr_patch, hr_patch).
        optimizer:       PyTorch optimizer.
        loss_fn:         Loss function.
        device:          Device to train on (CPU/CUDA).
        scaler:          GradScaler for Automatic Mixed Precision (optional).
        gradient_clip:   Maximum norm for gradient clipping. 0 means disabled.
        sleep_per_batch: Seconds to sleep after each batch update.
                         Use this to throttle GPU utilisation (e.g. 0.04 s
                         typically keeps an RTX 3050 around 85-90 %).
                         0 = no throttle (full speed).

    Returns:
        Average loss for the epoch.
    """
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)

    throttle = sleep_per_batch > 0.0 and device.type == "cuda"

    pbar = tqdm(dataloader, desc="Training")
    for batch_idx, (lr_img, hr_img) in enumerate(pbar):
        lr_img = lr_img.to(device, non_blocking=True)
        hr_img = hr_img.to(device, non_blocking=True)

        optimizer.zero_grad()

        # Mixed precision support
        if scaler is not None:
            with torch.amp.autocast('cuda'):
                sr_img = model(lr_img)
                loss = loss_fn(sr_img, hr_img)

            scaler.scale(loss).backward()

            if gradient_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

            scaler.step(optimizer)
            scaler.update()
        else:
            sr_img = model(lr_img)
            loss = loss_fn(sr_img, hr_img)
            loss.backward()

            if gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

            optimizer.step()

        total_loss += loss.item()

        # GPU throttle: flush all pending CUDA work then pause the CPU,
        # giving the GPU idle time so its utilisation stays below the cap.
        if throttle:
            torch.cuda.synchronize()
            time.sleep(sleep_per_batch)

        if batch_idx % 10 == 0:
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / num_batches
    return avg_loss



@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device
) -> Dict[str, float]:
    """
    Execute validation over the complete validation dataloader.
    
    Args:
        model: Super-resolution model.
        dataloader: Validation dataloader yielding (lr_patch, hr_patch).
        loss_fn: Loss function.
        device: CPU or CUDA device.
        
    Returns:
        Dictionary containing metric averages: 'loss', 'psnr', 'ssim'.
    """
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    num_batches = len(dataloader)

    pbar = tqdm(dataloader, desc="Validation")
    for lr_img, hr_img in pbar:
        lr_img = lr_img.to(device, non_blocking=True)
        hr_img = hr_img.to(device, non_blocking=True)

        sr_img = model(lr_img)
        
        # Calculate loss securely clamped SR representation
        loss = loss_fn(sr_img, hr_img)
        total_loss += loss.item()

        # Calculate metrics
        # Clamp output to valid range before calculating PSNR/SSIM
        sr_img_clamped = torch.clamp(sr_img, 0.0, 1.0)
        total_psnr += calculate_psnr(sr_img_clamped, hr_img).item()
        total_ssim += calculate_ssim(sr_img_clamped, hr_img).item()

    avg_loss = total_loss / num_batches
    avg_psnr = total_psnr / num_batches
    avg_ssim = total_ssim / num_batches

    return {
        "loss": avg_loss,
        "psnr": avg_psnr,
        "ssim": avg_ssim
    }
