"""
src/evaluation/evaluator.py
---------------------------
Orchestrates isolated validation sequences for Super-Resolution models,
computing metric batches or evaluating large images via patch stitching.
"""

from typing import Dict, Optional, Tuple
import logging
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.metrics import calculate_psnr, calculate_ssim

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Independent evaluating agent for a single model across datasets or large individual images.
    """

    def __init__(self, model: nn.Module, device: torch.device):
        """
        Initialise evaluator.
        
        Args:
            model: Instantiated and loaded PyTorch model.
            device: Computing device.
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Evaluate the model across all patches provided by the DataLoader.
        
        Returns:
            Dictionary with aggregated psnr, ssim.
        """
        total_psnr = 0.0
        total_ssim = 0.0
        num_batches = len(dataloader)
        
        if num_batches == 0:
            return {"psnr": 0.0, "ssim": 0.0}

        for lr_img, hr_img in tqdm(dataloader, desc="Evaluating", leave=False):
            lr_img = lr_img.to(self.device, non_blocking=True)
            hr_img = hr_img.to(self.device, non_blocking=True)

            sr_img = self.model(lr_img)
            sr_img_clamped = torch.clamp(sr_img, 0.0, 1.0)
            
            total_psnr += calculate_psnr(sr_img_clamped, hr_img).item()
            total_ssim += calculate_ssim(sr_img_clamped, hr_img).item()

        return {
            "psnr": total_psnr / num_batches,
            "ssim": total_ssim / num_batches,
        }

    @torch.no_grad()
    def evaluate_single(self, lr_image: torch.Tensor) -> torch.Tensor:
        """
        Evaluate a single tensor directly (e.g. 1 batch size limit).
        
        Args:
            lr_image: Tensor of shape (1, C, H, W)
            
        Returns:
            Upscaled high resolution SR prediction matching scale.
        """
        lr_image = lr_image.to(self.device)
        
        # Determine if we can just forward pass it directly (Convolutional networks tolerate arbitrary sizes)
        # Note: If memory becomes an issue on massive images (e.g., 4Kx4K), 
        # evaluate_large_image (patch-stitching) below handles that safely.
        
        start_t = time.time()
        sr_img = self.model(lr_image)
        logger.debug(f"Direct inference took {time.time() - start_t:.3f}s")
        return torch.clamp(sr_img, 0.0, 1.0)
        
    @torch.no_grad()
    def evaluate_large_image(
        self, 
        lr_image: torch.Tensor, 
        patch_size: int = 128, 
        stride: int = 128
    ) -> torch.Tensor:
        """
        Reconstruct a massive image cleanly via patch decomposition and 
        re-stitching, resolving VRAM exhaustion limits.
        
        Args:
            lr_image: Single full sized image tensor (1, C, H, W).
            patch_size: Tile width/height to slice for batching.
            stride: Overlap step value. If stride == patch_size, 0 overlap.
            
        Returns:
            Stitched High resolution predicted image block.
        """
        # Ensure correct batch dims
        if lr_image.dim() == 3:
            lr_image = lr_image.unsqueeze(0)
            
        B, C, H, W = lr_image.shape
        lr_image = lr_image.to(self.device)
        
        sr_image = torch.zeros_like(lr_image, device=self.device)
        weights = torch.zeros_like(lr_image, device=self.device)
        
        # Sliding window loops
        for y_top in range(0, H - patch_size + 1, stride):
            for x_left in range(0, W - patch_size + 1, stride):
                # Extract patch
                lr_patch = lr_image[:, :, y_top:y_top+patch_size, x_left:x_left+patch_size]
                
                # Predict
                sr_patch = self.model(lr_patch)
                
                # Merge into continuous matrix adding weights
                sr_image[:, :, y_top:y_top+patch_size, x_left:x_left+patch_size] += sr_patch
                weights[:, :, y_top:y_top+patch_size, x_left:x_left+patch_size] += 1.0
                
        # To handle remainder borders without overlaps if image size doesn't subdivide evenly:
        # A common practice is just overlapping the far corner tight back up:
        if (H - patch_size) % stride != 0:
            y_top = H - patch_size
            for x_left in range(0, W - patch_size + 1, stride):
                lr_patch = lr_image[:, :, y_top:y_top+patch_size, x_left:x_left+patch_size]
                sr_image[:, :, y_top:y_top+patch_size, x_left:x_left+patch_size] += self.model(lr_patch)
                weights[:, :, y_top:y_top+patch_size, x_left:x_left+patch_size] += 1.0

        if (W - patch_size) % stride != 0:
            x_left = W - patch_size
            for y_top in range(0, H - patch_size + 1, stride):
                lr_patch = lr_image[:, :, y_top:y_top+patch_size, x_left:x_left+patch_size]
                sr_image[:, :, y_top:y_top+patch_size, x_left:x_left+patch_size] += self.model(lr_patch)
                weights[:, :, y_top:y_top+patch_size, x_left:x_left+patch_size] += 1.0

        # Corner missing
        if (H - patch_size) % stride != 0 and (W - patch_size) % stride != 0:
            lr_patch = lr_image[:, :, H - patch_size:H, W - patch_size:W]
            sr_image[:, :, H - patch_size:H, W - patch_size:W] += self.model(lr_patch)
            weights[:, :, H - patch_size:H, W - patch_size:W] += 1.0

        # Prevent zero division logic error and average weights down
        sr_image /= weights.clamp(min=1.0)
        return torch.clamp(sr_image, 0.0, 1.0)
