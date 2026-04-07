"""
src/training/perceptual_loss.py
--------------------------------
VGG16-based perceptual (feature-matching) loss for super-resolution.

Why perceptual loss?
    Pixel-wise (L1/MSE) losses optimise for PSNR but often produce blurry
    outputs because they penalise all deviations equally.  Perceptual loss
    minimises the difference in *deep feature space* (learned by VGG16 on
    ImageNet), which correlates better with human perception of sharpness
    and texture.

Single-channel note:
    SWIR imagery is single-band; VGG16 expects 3-channel RGB.
    We replicate the channel (1→3) before passing through VGG.

Usage:
    from src.training.perceptual_loss import PerceptualLoss, build_perceptual_loss

    loss_fn = PerceptualLoss(layer_weights={"relu2_2": 1.0, "relu3_3": 0.5})
    loss = loss_fn(sr_image, hr_image)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# VGG Feature Extractor
# ---------------------------------------------------------------------------

#: Named checkpoints within VGG16's feature block.
#: Key = friendly name, Value = index in vgg16.features (inclusive end).
_VGG_LAYER_MAP: Dict[str, int] = {
    "relu1_2": 4,
    "relu2_2": 9,
    "relu3_3": 16,
    "relu4_3": 23,
    "relu5_3": 30,
}


class VGGFeatureExtractor(nn.Module):
    """
    Extracts intermediate feature maps from VGG16.

    Slices the VGG16 feature block at the requested layer checkpoints,
    freezes all weights, and returns feature tensors for perceptual comparison.

    Args:
        layer_names: List of layer names to extract (keys of ``_VGG_LAYER_MAP``).
                     Defaults to ``["relu2_2", "relu3_3"]``.
        pretrained:  Load ImageNet-pretrained weights (recommended).
    """

    def __init__(
        self,
        layer_names: Optional[List[str]] = None,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if layer_names is None:
            layer_names = ["relu2_2", "relu3_3"]

        for name in layer_names:
            if name not in _VGG_LAYER_MAP:
                raise ValueError(
                    f"Unknown VGG layer '{name}'. "
                    f"Available: {list(_VGG_LAYER_MAP.keys())}"
                )

        self.layer_names = layer_names
        max_idx = max(_VGG_LAYER_MAP[n] for n in layer_names)

        # Load VGG16 and slice up to the deepest needed layer
        if pretrained:
            weights = tv_models.VGG16_Weights.IMAGENET1K_V1
            vgg = tv_models.vgg16(weights=weights)
        else:
            vgg = tv_models.vgg16(weights=None)

        # Only keep the needed layers
        self.features = nn.Sequential(*list(vgg.features.children())[: max_idx + 1])

        # Freeze — we never update VGG weights
        for param in self.features.parameters():
            param.requires_grad = False

        # ImageNet normalisation constants
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

        logger.info(
            "VGGFeatureExtractor initialised. Layers: %s. Pretrained: %s",
            layer_names, pretrained,
        )

    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ImageNet normalisation after expanding to 3 channels."""
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)           # (B,1,H,W) → (B,3,H,W)
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Run a forward pass and collect features at requested checkpoints.

        Args:
            x: Image tensor (B, 1 or 3, H, W) in [0, 1].

        Returns:
            Dict mapping layer name → feature tensor.
        """
        x = self._normalise(x)
        features: Dict[str, torch.Tensor] = {}
        checkpoints = {_VGG_LAYER_MAP[n]: n for n in self.layer_names}

        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx in checkpoints:
                features[checkpoints[idx]] = x

        return features


# ---------------------------------------------------------------------------
# Perceptual Loss Module
# ---------------------------------------------------------------------------

class PerceptualLoss(nn.Module):
    """
    Multi-layer perceptual loss based on VGG16 feature distances.

    Computes a weighted sum of L1 distances between feature maps of the
    predicted SR image and the HR target at multiple VGG layers.

    Args:
        layer_weights: Dict mapping VGG layer name → scalar weight.
                       Example: ``{"relu2_2": 1.0, "relu3_3": 0.5}``
        pixel_weight:  Weight for the pixel-wise L1 loss component.
                       Set to 0 to use pure perceptual loss.
        pretrained:    Use ImageNet pre-trained VGG16 weights.

    Example::

        loss_fn = PerceptualLoss(
            layer_weights={"relu2_2": 1.0, "relu3_3": 0.5},
            pixel_weight=0.1,
        )
        loss = loss_fn(sr, hr)
    """

    def __init__(
        self,
        layer_weights: Optional[Dict[str, float]] = None,
        pixel_weight: float = 0.1,
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        if layer_weights is None:
            layer_weights = {"relu2_2": 1.0, "relu3_3": 0.5}

        self.layer_weights = layer_weights
        self.pixel_weight = pixel_weight

        self.vgg = VGGFeatureExtractor(
            layer_names=list(layer_weights.keys()),
            pretrained=pretrained,
        )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute perceptual loss between ``pred`` and ``target``.

        Args:
            pred:   SR output tensor  (B, C, H, W) in [0, 1].
            target: HR ground-truth tensor (B, C, H, W) in [0, 1].

        Returns:
            Scalar loss tensor.
        """
        total_loss = torch.tensor(0.0, device=pred.device, requires_grad=True)

        # Optional pixel-level component
        if self.pixel_weight > 0:
            pixel_loss = F.l1_loss(pred, target)
            total_loss = total_loss + self.pixel_weight * pixel_loss

        # VGG feature losses
        pred_features   = self.vgg(pred.clamp(0, 1))
        target_features = self.vgg(target.clamp(0, 1))

        for layer_name, weight in self.layer_weights.items():
            feat_loss = F.l1_loss(
                pred_features[layer_name],
                target_features[layer_name].detach(),   # target features don't need grad
            )
            total_loss = total_loss + weight * feat_loss

        return total_loss


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def build_perceptual_loss(cfg) -> PerceptualLoss:
    """
    Construct a PerceptualLoss from the project config.

    Expected config schema (all optional, falls back to defaults)::

        loss:
          perceptual:
            layer_weights:
              relu2_2: 1.0
              relu3_3: 0.5
            pixel_weight: 0.1
            pretrained: true

    Args:
        cfg: OmegaConf DictConfig.

    Returns:
        Configured PerceptualLoss instance.
    """
    pcfg = getattr(getattr(cfg, "loss", None), "perceptual", None)

    if pcfg is not None:
        layer_weights = dict(getattr(pcfg, "layer_weights", {"relu2_2": 1.0, "relu3_3": 0.5}))
        pixel_weight  = float(getattr(pcfg, "pixel_weight", 0.1))
        pretrained    = bool(getattr(pcfg, "pretrained", True))
    else:
        layer_weights = {"relu2_2": 1.0, "relu3_3": 0.5}
        pixel_weight  = 0.1
        pretrained    = True

    logger.info(
        "Building PerceptualLoss | layers=%s | pixel_weight=%.2f | pretrained=%s",
        list(layer_weights.keys()), pixel_weight, pretrained,
    )
    return PerceptualLoss(
        layer_weights=layer_weights,
        pixel_weight=pixel_weight,
        pretrained=pretrained,
    )
