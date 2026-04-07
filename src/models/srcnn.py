"""
src/models/srcnn.py
====================
Purpose:
    Super-Resolution Convolutional Neural Network (SRCNN) for single-band
    (SWIR) satellite imagery.

Architecture:
    Based on Dong et al. (2014) with adapted kernel sizes and a configurable
    depth extension for stronger non-linear mapping.

    Input (LR, upsampled to HR size)
        │
        ▼
    [Conv1] Feature Extraction       — large kernel (9×9), many filters
        │ ReLU
        ▼
    [Conv2] Non-linear Mapping       — medium kernel (5×5)
        │ ReLU
        ▼
    [ConvN] (optional extra layers)   — configurable depth
        │ ReLU
        ▼
    [Out]  Reconstruction            — 5×5, output channels, no activation
        │
        ▼
    Output (SR, same spatial size as input)

Key properties:
    • Operates on LR images already upsampled to HR resolution (e.g. bicubic).
    • Lightweight: ~57 K parameters in default (3-layer) configuration.
    • Extended mode: add extra_layers for more expressive mapping.

Reference:
    Dong, C. et al. "Learning a Deep Convolutional Network for Image
    Super-Resolution." ECCV 2014. https://arxiv.org/abs/1501.00092
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base_model import BaseModel
from .blocks import ConvBlock


class SRCNN(BaseModel):
    """
    Super-Resolution CNN for SWIR satellite image upscaling.

    The model expects its input to be a **bicubic-upsampled** LR image,
    i.e. it has the same spatial dimensions as the HR target.  SRCNN then
    refines the blurry input towards a sharper, high-frequency HR image.

    Args:
        in_channels:   Number of input channels  (1 for single-band SWIR).
        out_channels:  Number of output channels (1 for single-band SWIR).
        f1:            Filters in the extraction layer.  Default: 64.
        f2:            Filters in the mapping layer(s). Default: 32.
        extra_layers:  Number of additional 3×3 mapping convolutions to
                       insert between layer 2 and the output.  Default: 0
                       reproduces the original 3-layer SRCNN exactly.

    Configuration (from config.yaml):

        model:
          name: srcnn
          in_channels: 1
          out_channels: 1
          base_filters: 64        # maps to f1
          srcnn:
            f1: 64
            f2: 32
            extra_layers: 0

    Example:
        >>> model = SRCNN(in_channels=1, out_channels=1)
        >>> lr_up = torch.rand(4, 1, 64, 64)   # bicubic-upsampled LR
        >>> sr = model(lr_up)
        >>> sr.shape
        torch.Size([4, 1, 64, 64])
    """

    model_name = "srcnn"

    def __init__(
        self,
        in_channels:  int = 1,
        out_channels: int = 1,
        f1:           int = 64,
        f2:           int = 32,
        extra_layers: int = 0,
    ) -> None:
        super().__init__()

        # ── Layer 1: Feature extraction ───────────────────────────────────
        # Large receptive field captures wide SWIR radiance context
        self.extraction = ConvBlock(
            in_channels, f1,
            kernel_size=9,
            use_bn=False,       # No BN in SRCNN — follows original paper
            activation=nn.ReLU,
        )

        # ── Layer 2 (+optional extras): Non-linear mapping ────────────────
        mapping_layers: list[nn.Module] = [
            ConvBlock(
                f1, f2,
                kernel_size=1,  # 1×1 conv = point-wise channel mixing
                use_bn=False,
                activation=nn.ReLU,
            )
        ]
        for _ in range(extra_layers):
            mapping_layers.append(
                ConvBlock(
                    f2, f2,
                    kernel_size=3,
                    use_bn=False,
                    activation=nn.ReLU,
                )
            )
        self.mapping = nn.Sequential(*mapping_layers)

        # ── Output layer: Reconstruction ──────────────────────────────────
        # No activation — output is the residual / reconstructed image
        self.reconstruction = ConvBlock(
            f2, out_channels,
            kernel_size=5,
            use_bn=False,
            activation=None,   # Raw pixel values, clipped by loss or post-proc
        )

        # Initialise with Kaiming He (defined in BaseModel)
        self.initialize_weights()

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run one forward pass of SRCNN.

        Args:
            x: Bicubic-upsampled LR tensor of shape (B, C_in, H, W)
               with values in ``[0, 1]``.

        Returns:
            SR tensor of shape (B, C_out, H, W).
            Output is NOT clamped — apply ``torch.clamp(out, 0, 1)``
            after the loss if needed.
        """
        x = self.extraction(x)      # → (B, f1, H, W)
        x = self.mapping(x)         # → (B, f2, H, W)
        x = self.reconstruction(x)  # → (B, C_out, H, W)
        return x


# ---------------------------------------------------------------------------
# Convenience constructor (mirrors config.yaml layout)
# ---------------------------------------------------------------------------

def build_srcnn_from_cfg(cfg) -> SRCNN:
    """
    Instantiate SRCNN from an OmegaConf / DictConfig config object.

    Expected config keys::

        model:
          in_channels: 1
          out_channels: 1
          srcnn:
            f1: 64
            f2: 32
            extra_layers: 0

    Args:
        cfg: OmegaConf DictConfig.

    Returns:
        Configured SRCNN instance.
    """
    s = cfg.model.get("srcnn", {})
    return SRCNN(
        in_channels=cfg.model.in_channels,
        out_channels=cfg.model.out_channels,
        f1=s.get("f1", 64),
        f2=s.get("f2", 32),
        extra_layers=s.get("extra_layers", 0),
    )
