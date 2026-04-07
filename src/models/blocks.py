"""
src/models/blocks.py
=====================
Purpose:
    Reusable, composable building blocks for convolutional super-resolution
    architectures. All blocks are independent nn.Module subclasses so they
    can be mixed and matched across SRCNN, U-Net, and future architectures
    (attention-based, GAN discriminators, etc.).

Design principles:
    • Every block is fully configured via constructor arguments — no magic
      numbers inside forward().
    • BatchNorm and activation are optional so blocks can be stacked without
      redundant normalisation.
    • Upsample and PixelShuffle variants are provided so the caller
      chooses which upsampling strategy to use.

Blocks defined here:
    ConvBlock        — Conv2d → (BN) → Activation
    ResidualBlock    — 2×ConvBlock + identity skip
    ChannelAttention — Squeeze-and-Excitation (SE) gate for future use
    UpsampleBlock    — Bilinear or PixelShuffle upsampling
    DownsampleBlock  — MaxPool or strided conv downsampling
"""

from __future__ import annotations

from typing import Optional, Type

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# Type alias
# ===========================================================================
ActivationType = Type[nn.Module]   # e.g. nn.ReLU, nn.LeakyReLU, nn.SiLU


# ===========================================================================
# ConvBlock
# ===========================================================================

class ConvBlock(nn.Module):
    """
    Basic convolution block:  Conv2d → [BatchNorm2d] → [Activation].

    This is the workhorse used by every other block in this file.
    Keeps padding = 'same' semantics by computing it from kernel_size
    so spatial dimensions are preserved.

    Args:
        in_channels:   Number of input feature channels.
        out_channels:  Number of output feature channels.
        kernel_size:   Convolution kernel size (odd integer). Default: 3.
        stride:        Convolution stride. Default: 1.
        dilation:      Dilation factor for atrous convolution. Default: 1.
        groups:        Number of blocked connections (e.g. depthwise). Default: 1.
        bias:          Include bias term (disabled when use_bn=True). Default: True.
        use_bn:        Apply Batch Normalisation after conv. Default: True.
        activation:    Activation class to instantiate (nn.ReLU, nn.LeakyReLU …).
                       Pass ``None`` to skip activation. Default: nn.ReLU.
        inplace:       Whether the activation should be in-place. Default: True.

    Example:
        >>> block = ConvBlock(1, 64, kernel_size=9, use_bn=False)
        >>> out = block(torch.rand(2, 1, 64, 64))
        >>> out.shape
        torch.Size([2, 64, 64, 64])
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        kernel_size:  int = 3,
        stride:       int = 1,
        dilation:     int = 1,
        groups:       int = 1,
        bias:         bool = True,
        use_bn:       bool = True,
        activation:   Optional[ActivationType] = nn.ReLU,
        inplace:      bool = True,
    ) -> None:
        super().__init__()

        # 'same' padding — keeps (H, W) constant when stride=1
        padding = dilation * (kernel_size - 1) // 2

        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=bias and not use_bn,   # BN subsumes bias
            )
        ]

        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))

        if activation is not None:
            try:
                layers.append(activation(inplace=inplace))
            except TypeError:
                # Some activations (e.g. nn.GELU) don't accept 'inplace'
                layers.append(activation())

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C_in, H, W).

        Returns:
            Tensor (B, C_out, H', W'). H' = H, W' = W when stride=1.
        """
        return self.block(x)


# ===========================================================================
# ResidualBlock
# ===========================================================================

class ResidualBlock(nn.Module):
    """
    Residual block:  x → ConvBlock → ConvBlock + x  (identity skip).

    Inspired by EDSR (Enhanced Deep SR) — no BN inside residual path
    by default, matching best practices for image restoration tasks.
    The skip connection is a 1×1 conv if channel counts differ.

    Args:
        channels:    Number of channels (input = output). Default: 64.
        kernel_size: Convolution kernel size. Default: 3.
        activation:  Activation class after first conv. Default: nn.ReLU.
        use_bn:      Apply BN inside the residual path. Default: False.
        res_scale:   Multiply residual branch output by this factor before
                     adding to identity (helps with training stability).
                     Default: 1.0.

    Example:
        >>> block = ResidualBlock(64)
        >>> out = block(torch.rand(2, 64, 32, 32))
        >>> out.shape
        torch.Size([2, 64, 32, 32])
    """

    def __init__(
        self,
        channels:    int = 64,
        kernel_size: int = 3,
        activation:  ActivationType = nn.ReLU,
        use_bn:      bool = False,
        res_scale:   float = 1.0,
    ) -> None:
        super().__init__()

        self.res_scale = res_scale

        self.conv1 = ConvBlock(
            channels, channels,
            kernel_size=kernel_size,
            use_bn=use_bn,
            activation=activation,
        )
        # No activation after second conv inside the residual branch
        self.conv2 = ConvBlock(
            channels, channels,
            kernel_size=kernel_size,
            use_bn=use_bn,
            activation=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C, H, W).

        Returns:
            Output tensor (B, C, H, W) — residual added to identity.
        """
        residual = self.conv2(self.conv1(x))
        return x + self.res_scale * residual


# ===========================================================================
# ChannelAttention  (Squeeze-and-Excitation)
# ===========================================================================

class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation (SE) channel attention block.

    Recalibrates channel-wise feature responses by modelling inter-channel
    dependencies.  Acts as a plug-in gate on top of any convolutional block.

    Useful for SR because different feature channels carry different
    frequency information from the SWIR band.

    Reference:
        Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018.

    Args:
        channels:    Number of input/output channels.
        reduction:   Channel reduction ratio inside the SE bottleneck.
                     Default: 16.

    Example:
        >>> se = ChannelAttention(64, reduction=16)
        >>> x = torch.rand(2, 64, 32, 32)
        >>> out = se(x)
        >>> out.shape
        torch.Size([2, 64, 32, 32])
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()

        mid = max(channels // reduction, 1)

        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),          # spatial squeeze → (B, C, 1, 1)
            nn.Flatten(),                      # → (B, C)
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),                      # channel weights in (0, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C, H, W).

        Returns:
            Channel-recalibrated tensor (B, C, H, W).
        """
        weights = self.gate(x)                  # (B, C)
        weights = weights.unsqueeze(-1).unsqueeze(-1)   # (B, C, 1, 1)
        return x * weights


# ===========================================================================
# UpsampleBlock
# ===========================================================================

class UpsampleBlock(nn.Module):
    """
    Flexible upsampling block supporting two strategies:

    1. ``'interpolate'`` — bilinear upsampling followed by a 3×3 conv to
       remove checkerboard artefacts.  Fast and stable.

    2. ``'pixelshuffle'`` — sub-pixel convolution (pixel shuffle) for
       learned upsampling.  Higher quality but requires ``scale**2 × C``
       intermediate channels.

    Args:
        in_channels:  Number of input channels.
        out_channels: Number of output channels.
        scale:        Upsampling factor (2 or 4). Default: 2.
        mode:         ``'interpolate'`` or ``'pixelshuffle'``. Default: ``'interpolate'``.
        use_bn:       Apply BN after the conv. Default: False.
        activation:   Activation after conv. Default: nn.ReLU.

    Example:
        >>> up = UpsampleBlock(64, 64, scale=2, mode='interpolate')
        >>> out = up(torch.rand(2, 64, 32, 32))
        >>> out.shape
        torch.Size([2, 64, 64, 64])
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        scale:        int = 2,
        mode:         str = "interpolate",
        use_bn:       bool = False,
        activation:   Optional[ActivationType] = nn.ReLU,
    ) -> None:
        super().__init__()

        self.scale = scale
        self.mode  = mode.lower()

        if self.mode == "interpolate":
            # Bilinear upsample (no learnable params) + refine conv
            self.upsample = nn.Upsample(
                scale_factor=scale, mode="bilinear", align_corners=False
            )
            self.conv = ConvBlock(
                in_channels, out_channels,
                kernel_size=3, use_bn=use_bn, activation=activation,
            )

        elif self.mode == "pixelshuffle":
            # Sub-pixel conv: inflate channels then fold into spatial dims
            # out spatial = in_spatial × scale
            # intermediate channels = out_channels × scale²
            ps_channels = out_channels * (scale ** 2)
            self.conv       = ConvBlock(
                in_channels, ps_channels,
                kernel_size=3, use_bn=False, activation=None,
            )
            self.pixel_shuffle = nn.PixelShuffle(scale)
            # Optional post-shuffle refinement
            self.refine = ConvBlock(
                out_channels, out_channels,
                kernel_size=3, use_bn=use_bn, activation=activation,
            )

        else:
            raise ValueError(
                f"Unknown upsample mode '{mode}'. "
                "Choose 'interpolate' or 'pixelshuffle'."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C_in, H, W).

        Returns:
            Upsampled tensor (B, C_out, H×scale, W×scale).
        """
        if self.mode == "interpolate":
            x = self.upsample(x)
            x = self.conv(x)
        else:
            x = self.conv(x)
            x = self.pixel_shuffle(x)
            x = self.refine(x)
        return x


# ===========================================================================
# DownsampleBlock
# ===========================================================================

class DownsampleBlock(nn.Module):
    """
    Downsampling block supporting two strategies:

    1. ``'maxpool'`` — MaxPool2d(2) → ConvBlock.
    2. ``'strided'`` — Strided Conv2d(stride=2) (learns to downsample).

    Strided conv is preferred for SR encoders because it retains
    information that MaxPool discards.

    Args:
        in_channels:  Number of input channels.
        out_channels: Number of output channels.
        mode:         ``'maxpool'`` or ``'strided'``. Default: ``'strided'``.
        use_bn:       Apply BN. Default: True.
        activation:   Activation. Default: nn.ReLU.

    Example:
        >>> down = DownsampleBlock(64, 128, mode='strided')
        >>> out = down(torch.rand(2, 64, 64, 64))
        >>> out.shape
        torch.Size([2, 128, 32, 32])
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        mode:         str = "strided",
        use_bn:       bool = True,
        activation:   Optional[ActivationType] = nn.ReLU,
    ) -> None:
        super().__init__()

        self.mode = mode.lower()

        if self.mode == "maxpool":
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.conv = ConvBlock(
                in_channels, out_channels,
                kernel_size=3, use_bn=use_bn, activation=activation,
            )
        elif self.mode == "strided":
            # stride=2 conv halves spatial dims without an explicit pool
            self.conv = ConvBlock(
                in_channels, out_channels,
                kernel_size=4, stride=2,
                use_bn=use_bn, activation=activation,
            )
        else:
            raise ValueError(
                f"Unknown downsample mode '{mode}'. "
                "Choose 'maxpool' or 'strided'."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C_in, H, W).

        Returns:
            Downsampled tensor (B, C_out, H//2, W//2).
        """
        if self.mode == "maxpool":
            x = self.pool(x)
        return self.conv(x)
