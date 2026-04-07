"""
src/models/esrgan.py
---------------------
ESRGAN Generator — Enhanced Super-Resolution Generative Adversarial Network.
(Wang et al., 2018 — arXiv:1809.00219)

Architecture: Trunk of Residual-in-Residual Dense Blocks (RRDB) + PixelShuffle upsampler.

Key differences from SRGAN:
  • No Batch Norm (improves perceptual quality and training stability)
  • RRDB blocks replace single Residual Blocks (deeper, denser connections)
  • Residual scaling (β=0.2) for stable training

Single-band SWIR note:
    in_channels=1, out_channels=1 — the model works natively on single-band data.

Usage:
    from src.models.esrgan import ESRGANGenerator, build_esrgan_from_cfg
    model = build_esrgan_from_cfg(cfg)
    sr = model(lr_image)   # (B, 1, H, W) → (B, 1, H*scale, W*scale)
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import BaseModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------

class DenseBlock(nn.Module):
    """
    Dense Block: 5 conv layers with dense (concatenated) connections.
    Each layer takes all previous feature maps as input — maximises feature reuse.

    Args:
        num_features: Channel width (growth channels).
        growth:       Extra channels from each dense connection.
        res_scale:    Residual scaling factor for stable training.
    """

    def __init__(
        self,
        num_features: int = 64,
        growth: int = 32,
        res_scale: float = 0.2,
    ) -> None:
        super().__init__()
        self.res_scale = res_scale
        ch = num_features

        self.conv1 = nn.Conv2d(ch,           growth, 3, 1, 1)
        self.conv2 = nn.Conv2d(ch + growth,  growth, 3, 1, 1)
        self.conv3 = nn.Conv2d(ch + growth*2, growth, 3, 1, 1)
        self.conv4 = nn.Conv2d(ch + growth*3, growth, 3, 1, 1)
        self.conv5 = nn.Conv2d(ch + growth*4, ch,     3, 1, 1)

        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        # Init last conv to near-zero for stable start
        nn.init.constant_(self.conv5.weight, 0.1)
        nn.init.zeros_(self.conv5.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x,  x1], 1)))
        x3 = self.lrelu(self.conv3(torch.cat([x,  x1, x2], 1)))
        x4 = self.lrelu(self.conv4(torch.cat([x,  x1, x2, x3], 1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], 1))
        return x + self.res_scale * x5


class RRDB(nn.Module):
    """
    Residual-in-Residual Dense Block (RRDB).
    Three DenseBlocks with an outer residual connection.

    Args:
        num_features: Channel width.
        growth:       Dense growth channels.
        res_scale:    Residual scale applied to the RRDB block output.
    """

    def __init__(
        self,
        num_features: int = 64,
        growth: int = 32,
        res_scale: float = 0.2,
    ) -> None:
        super().__init__()
        self.res_scale = res_scale
        self.dense1 = DenseBlock(num_features, growth, res_scale)
        self.dense2 = DenseBlock(num_features, growth, res_scale)
        self.dense3 = DenseBlock(num_features, growth, res_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dense1(x)
        out = self.dense2(out)
        out = self.dense3(out)
        return x + self.res_scale * out


# ---------------------------------------------------------------------------
# ESRGAN Generator
# ---------------------------------------------------------------------------

class ESRGANGenerator(BaseModel):
    """
    ESRGAN Generator Network.

    Architecture:
        Input Conv → N × RRDB Trunk → Conv → Upsample(×scale) → HR Conv → Output

    Args:
        in_channels:  Input channels (1 for SWIR).
        out_channels: Output channels (1 for SWIR).
        num_features: Channel width in the trunk.
        num_rrdb:     Number of RRDB blocks (default 16; paper uses 23).
        scale_factor: Upscaling factor (must be power of 2: 2, 4, 8).
        growth:       Dense growth channels per DenseBlock.
    """

    model_name = "esrgan"

    def __init__(
        self,
        in_channels:  int = 1,
        out_channels: int = 1,
        num_features: int = 64,
        num_rrdb:     int = 16,
        scale_factor: int = 4,
        growth:       int = 32,
    ) -> None:
        super().__init__()

        if scale_factor not in (2, 4, 8):
            raise ValueError(f"scale_factor must be 2, 4, or 8. Got {scale_factor}.")

        self.scale_factor = scale_factor

        # ── Input feature extraction ─────────────────────────────────────
        self.conv_first = nn.Conv2d(in_channels, num_features, 3, 1, 1)

        # ── RRDB trunk ───────────────────────────────────────────────────
        self.trunk = nn.Sequential(*[RRDB(num_features, growth) for _ in range(num_rrdb)])
        self.conv_trunk = nn.Conv2d(num_features, num_features, 3, 1, 1)
        nn.init.constant_(self.conv_trunk.weight, 0.1)
        nn.init.zeros_(self.conv_trunk.bias)

        # ── Upsampling (repeated ×2 blocks) ─────────────────────────────
        upsample_layers: list[nn.Module] = []
        num_ups = {2: 1, 4: 2, 8: 3}[scale_factor]
        for _ in range(num_ups):
            upsample_layers += [
                nn.Conv2d(num_features, num_features * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.upsample = nn.Sequential(*upsample_layers)

        # ── HR reconstruction ────────────────────────────────────────────
        self.conv_hr   = nn.Conv2d(num_features, num_features, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_features, out_channels,  3, 1, 1)
        self.lrelu     = nn.LeakyReLU(0.2, inplace=True)

        logger.info(
            "ESRGANGenerator | RRDB×%d | ×%d | params: %s",
            num_rrdb, scale_factor,
            f"{sum(p.numel() for p in self.parameters()):,}",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: LR → SR.

        Args:
            x: LR input tensor (B, in_channels, H, W) in [0, 1].

        Returns:
            SR output tensor (B, out_channels, H×scale, W×scale).
        """
        feat = self.conv_first(x)
        trunk_out = self.conv_trunk(self.trunk(feat))
        feat = feat + trunk_out          # residual global skip

        feat = self.upsample(feat)
        feat = self.lrelu(self.conv_hr(feat))
        out  = self.conv_last(feat)
        return out


# ---------------------------------------------------------------------------
# Discriminator (for GAN training)
# ---------------------------------------------------------------------------

class ESRGANDiscriminator(nn.Module):
    """
    VGG-style patch discriminator for ESRGAN / GAN training.

    Outputs a scalar per image (real vs. fake).

    Args:
        in_channels: Input channels (same as generator output = 1 for SWIR).
        base_filters: Initial channel count; doubles at each stride-2 layer.
    """

    def __init__(self, in_channels: int = 1, base_filters: int = 64) -> None:
        super().__init__()
        nf = base_filters

        def _block(c_in, c_out, stride=1, bn=True):
            layers: list[nn.Module] = [
                nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=not bn),
            ]
            if bn:
                layers.append(nn.BatchNorm2d(c_out))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.body = nn.Sequential(
            # No BN on first layer (common practice)
            *_block(in_channels, nf,     stride=1, bn=False),
            *_block(nf,          nf,     stride=2),
            *_block(nf,          nf * 2, stride=1),
            *_block(nf * 2,      nf * 2, stride=2),
            *_block(nf * 2,      nf * 4, stride=1),
            *_block(nf * 4,      nf * 4, stride=2),
            *_block(nf * 4,      nf * 8, stride=1),
            *_block(nf * 8,      nf * 8, stride=2),
        )
        # Adaptive pool → flatten → FC head
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(nf * 8 * 4 * 4, 100),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(100, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------

def build_esrgan_from_cfg(cfg) -> ESRGANGenerator:
    """
    Instantiate ESRGANGenerator from a project OmegaConf config.

    Expected config section::

        model:
          name: "esrgan"
          in_channels: 1
          out_channels: 1
          esrgan:
            num_features: 64
            num_rrdb: 16
            growth: 32

    ``data.scale_factor`` is used as the upscaling factor.
    """
    mcfg = getattr(cfg.model, "esrgan", None)
    return ESRGANGenerator(
        in_channels  = cfg.model.in_channels,
        out_channels = cfg.model.out_channels,
        num_features = int(getattr(mcfg, "num_features", 64)) if mcfg else 64,
        num_rrdb     = int(getattr(mcfg, "num_rrdb",     16)) if mcfg else 16,
        scale_factor = int(cfg.data.scale_factor),
        growth       = int(getattr(mcfg, "growth",       32)) if mcfg else 32,
    )
