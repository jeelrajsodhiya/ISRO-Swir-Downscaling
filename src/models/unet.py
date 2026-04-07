"""
src/models/unet.py
===================
Purpose:
    U-Net adapted for single-band (SWIR) satellite image super-resolution.

Architecture:
                    ┌─────────────────────────────────────┐
                    │           ENCODER PATH               │
    Input (H×W)  →  [Stem]  ─skip0─►─────────────────────┐│
                     ↓ ×2                                  ││
                    [EncBlock1] ─skip1─►──────────────────┐││
                     ↓ ×2                                 │││
                    [EncBlock2] ─skip2─►─────────────────┐││││
                     ...                                  ││││
                    [Bottleneck]                          ││││
                     ↑ ×2                                 ││││
                    [DecBlock2] ←────────────────────────┘│││
                     ↑ ×2                                  │││
                    [DecBlock1] ←─────────────────────────┘││
                     ↑ ×2                                   ││
                    [DecBlock0] ←──────────────────────────┘│
                     ↓                                       │
                    [Head] ← 1×1 conv to out_channels        │
                     ↓                                       │
    Output (H×W)                                            └┘

Key properties:
    • depth configurable (2–4 is typical for SR).
    • base_filters doubles at each encoder level (standard U-Net scaling).
    • Bilinear upsampling in decoder (no checkerboard artefacts).
    • Optional residual learning: output = input + U-Net(input).
    • Attention gate (ChannelAttention SE) optionally added on skip paths.

Configuration:

    model:
      name: unet
      in_channels: 1
      out_channels: 1
      base_filters: 64
      unet:
        depth: 3
        upsample_mode: interpolate   # or pixelshuffle
        use_attention: false
        residual_learning: true
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from .base_model import BaseModel
from .blocks import (
    ChannelAttention,
    ConvBlock,
    DownsampleBlock,
    UpsampleBlock,
)


# ===========================================================================
# Internal sub-modules
# ===========================================================================

class _EncoderBlock(nn.Module):
    """
    One encoder stage:  [optional downsample] → ConvBlock → ConvBlock.

    Produces the skip connection tensor and the downsampled tensor.
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        downsample:   bool = True,
        use_attention: bool = False,
    ) -> None:
        super().__init__()

        self.downsample_flag = downsample
        self.down = DownsampleBlock(in_channels, in_channels, mode="maxpool") if downsample else nn.Identity()

        self.conv = nn.Sequential(
            ConvBlock(in_channels, out_channels, kernel_size=3, use_bn=True),
            ConvBlock(out_channels, out_channels, kernel_size=3, use_bn=True),
        )

        self.attention = ChannelAttention(out_channels) if use_attention else nn.Identity()

    def forward(self, x: torch.Tensor):
        """Returns (skip_tensor, output_tensor)."""
        if self.downsample_flag:
            # Pool first, then convolve — stores skip BEFORE pool
            skip = x
            x = self.down(x)         # halve spatial
            x = self.conv(x)
            x = self.attention(x)
            return skip, x
        else:
            # Stem — no downsampling, skip = output (identity)
            x = self.conv(x)
            x = self.attention(x)
            return x, x


class _DecoderBlock(nn.Module):
    """
    One decoder stage:  Upsample → concat(skip) → ConvBlock → ConvBlock.

    Args:
        in_channels:  Channels coming from the deeper decoder stage.
        skip_channels: Channels of the corresponding encoder skip.
        out_channels: Output channels after this decoder block.
        upsample_mode: 'interpolate' or 'pixelshuffle'.
    """

    def __init__(
        self,
        in_channels:   int,
        skip_channels: int,
        out_channels:  int,
        upsample_mode: str = "interpolate",
        use_attention: bool = False,
    ) -> None:
        super().__init__()

        self.up = UpsampleBlock(
            in_channels, in_channels,
            scale=2, mode=upsample_mode, use_bn=False, activation=None,
        )

        fused = in_channels + skip_channels
        self.conv = nn.Sequential(
            ConvBlock(fused, out_channels, kernel_size=3, use_bn=True),
            ConvBlock(out_channels, out_channels, kernel_size=3, use_bn=True),
        )

        self.attention = ChannelAttention(out_channels) if use_attention else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x    = self.up(x)                         # upsample ×2
        x    = _pad_to_match(x, skip)             # fix any 1-pixel border mismatch
        x    = torch.cat([skip, x], dim=1)        # concat along channel dim
        x    = self.conv(x)
        x    = self.attention(x)
        return x


def _pad_to_match(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Pad ``x`` on the right/bottom if its spatial dims are 1 pixel smaller
    than ``target`` (can happen when input is odd-sized).

    Args:
        x:      Tensor to pad, shape (B, C, H, W).
        target: Reference tensor, shape (B, C', H_t, W_t).

    Returns:
        Padded ``x`` matching target's (H, W).
    """
    dh = target.shape[2] - x.shape[2]
    dw = target.shape[3] - x.shape[3]
    if dh > 0 or dw > 0:
        x = nn.functional.pad(x, [0, dw, 0, dh], mode="replicate")
    return x


# ===========================================================================
# Full U-Net
# ===========================================================================

class UNet(BaseModel):
    """
    Configurable U-Net for SWIR super-resolution.

    The U-Net receives a **bicubic-upsampled LR image** (same spatial size
    as the HR target) and predicts the HR reconstruction.

    With ``residual_learning=True`` (default) the model learns the
    **residual** HR − LR_bicubic, which is easier to learn than the full
    mapping and typically converges faster.

    Args:
        in_channels:      Input channels (1 for single-band SWIR).
        out_channels:     Output channels (1).
        base_filters:     Filters in the first encoder block.  Each subsequent
                          encoder level doubles this count.  Default: 64.
        depth:            Number of encoder/decoder stages.  Default: 3.
                          Values: 2 (fastest), 3 (balanced), 4 (deepest).
        upsample_mode:    Upsampling mode: ``'interpolate'`` or
                          ``'pixelshuffle'``.  Default: ``'interpolate'``.
        use_attention:    Apply SE channel attention on encoder & decoder
                          feature maps.  Default: False.
        residual_learning: Learn HR − LR residual.  Default: True.

    Configuration (from config.yaml):

        model:
          name: unet
          in_channels: 1
          out_channels: 1
          base_filters: 64
          unet:
            depth: 3
            upsample_mode: interpolate
            use_attention: false
            residual_learning: true

    Example:
        >>> model = UNet(in_channels=1, out_channels=1, base_filters=32, depth=2)
        >>> lr_up = torch.rand(2, 1, 64, 64)
        >>> sr = model(lr_up)
        >>> sr.shape
        torch.Size([2, 1, 64, 64])
    """

    model_name = "unet"

    def __init__(
        self,
        in_channels:      int  = 1,
        out_channels:     int  = 1,
        base_filters:     int  = 64,
        depth:            int  = 3,
        upsample_mode:    str  = "interpolate",
        use_attention:    bool = False,
        residual_learning: bool = True,
    ) -> None:
        super().__init__()

        if depth < 1 or depth > 5:
            raise ValueError(f"depth must be between 1 and 5, got {depth}.")

        self.depth             = depth
        self.residual_learning = residual_learning

        # ── Build encoder ─────────────────────────────────────────────────
        # Channel schedule: [base, 2×base, 4×base, …]
        enc_ch: List[int] = [base_filters * (2 ** i) for i in range(depth + 1)]
        # enc_ch[0] = base_filters   (stem output)
        # enc_ch[k] = filters at depth k

        # Stem: no downsampling, converts image channels → base_filters
        self.stem = _EncoderBlock(
            in_channels, enc_ch[0],
            downsample=False, use_attention=use_attention,
        )

        # Encoder stages (each halves spatial resolution)
        self.encoders = nn.ModuleList([
            _EncoderBlock(
                enc_ch[i], enc_ch[i + 1],
                downsample=True, use_attention=use_attention,
            )
            for i in range(depth)
        ])

        # ── Bottleneck ────────────────────────────────────────────────────
        bn_ch = enc_ch[-1]
        self.bottleneck = nn.Sequential(
            ConvBlock(bn_ch, bn_ch * 2, kernel_size=3, use_bn=True),
            ConvBlock(bn_ch * 2, bn_ch, kernel_size=3, use_bn=True),
        )

        # ── Build decoder ─────────────────────────────────────────────────
        # Decoder reverses the encoder: each stage accepts bottleneck/prev
        # output + skip from the corresponding encoder level.
        self.decoders = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            # in_channels of decoder = enc_ch[i+1] (from deeper stage)
            # skip_channels          = enc_ch[i]   (from encoder)
            # out_channels           = enc_ch[i]   (same as skip)
            self.decoders.append(
                _DecoderBlock(
                    in_channels=enc_ch[i + 1],
                    skip_channels=enc_ch[i],
                    out_channels=enc_ch[i],
                    upsample_mode=upsample_mode,
                    use_attention=use_attention,
                )
            )

        # ── Head: 1×1 conv → output channels ─────────────────────────────
        self.head = ConvBlock(
            enc_ch[0], out_channels,
            kernel_size=1, use_bn=False, activation=None,
        )

        # ── Weight initialisation ─────────────────────────────────────────
        self.initialize_weights()

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run one forward pass of U-Net SR.

        Args:
            x: Bicubic-upsampled LR tensor (B, C_in, H, W) in ``[0, 1]``.

        Returns:
            SR tensor (B, C_out, H, W).  With ``residual_learning=True``
            the model's raw output is added back to ``x`` (residual form);
            otherwise the raw output is the SR image directly.
        """
        identity = x  # saved for residual addition

        # ── Encoder ───────────────────────────────────────────────────────
        stem_skip, x = self.stem(x)    # skip0 = stem features, no downscale

        enc_skips: List[torch.Tensor] = [stem_skip]
        for enc in self.encoders:
            skip, x = enc(x)
            enc_skips.append(skip)

        # enc_skips = [stem_features, enc1_input, enc2_input, ...]
        # The last element is the input to the deepest encoder (before pool)

        # ── Bottleneck ────────────────────────────────────────────────────
        x = self.bottleneck(x)

        # ── Decoder (reverse encoder order, skip from deepest → shallowest)
        # dec_skips: reverse order, starting from enc_skips[-1]
        # Note: enc_skips[k] = skip produced BEFORE enc stage k's pool
        for i, dec in enumerate(self.decoders):
            # Skip from encoder: deepest first (enc_skips[-1], -2, …)
            skip = enc_skips[-(i + 1)]
            x    = dec(x, skip)

        # After all decoder blocks, x has the same spatial size as stem output
        # Apply one more upsample to match stem input if depth > 0

        # ── Head ──────────────────────────────────────────────────────────
        x = self.head(x)

        # ── Residual learning ─────────────────────────────────────────────
        if self.residual_learning:
            # x is the residual: SR = LR_bicubic + residual
            return identity + x
        return x


# ---------------------------------------------------------------------------
# Convenience constructor
# ---------------------------------------------------------------------------

def build_unet_from_cfg(cfg) -> UNet:
    """
    Instantiate UNet from an OmegaConf / DictConfig config object.

    Expected config::

        model:
          in_channels: 1
          out_channels: 1
          base_filters: 64
          unet:
            depth: 3
            upsample_mode: interpolate
            use_attention: false
            residual_learning: true

    Args:
        cfg: OmegaConf DictConfig.

    Returns:
        Configured UNet instance.
    """
    u = cfg.model.get("unet", {})
    return UNet(
        in_channels=cfg.model.in_channels,
        out_channels=cfg.model.out_channels,
        base_filters=cfg.model.get("base_filters", 64),
        depth=u.get("depth", 3),
        upsample_mode=u.get("upsample_mode", "interpolate"),
        use_attention=u.get("use_attention", False),
        residual_learning=u.get("residual_learning", True),
    )
