"""
src/models/swinir.py
---------------------
SwinIR — Image Restoration with Swin Transformer.
(Liang et al., 2021 — arXiv:2108.10257)

Architecture:
    Shallow feature extraction (Conv) →
    Deep feature extraction (N × Residual Swin Transformer Blocks, RSTB) →
    Image reconstruction (Conv + PixelShuffle upsampler)

Each RSTB contains M Swin Transformer Layers (STL) with alternating
regular and shifted window attention.

Single-band SWIR note:
    in_channels=1 — works natively without any channel replication.

Usage:
    from src.models.swinir import SwinIR, build_swinir_from_cfg
    model = build_swinir_from_cfg(cfg)
    sr = model(lr_patch)   # (B, 1, H, W) → (B, 1, H*scale, W*scale)
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import BaseModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Swin Transformer Primitives
# ---------------------------------------------------------------------------

def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition feature map into non-overlapping windows.

    Args:
        x:           (B, H, W, C)
        window_size: Window size M.

    Returns:
        windows:     (num_windows*B, M, M, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return windows.view(-1, window_size, window_size, C)


def _window_reverse(
    windows: torch.Tensor,
    window_size: int,
    H: int,
    W: int,
) -> torch.Tensor:
    """
    Reverse window partition back to feature map.

    Args:
        windows:     (num_windows*B, M, M, C)
        window_size: Window size M.
        H, W:        Feature map height and width.

    Returns:
        x:           (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    """
    Window-based Multi-head Self-Attention (W-MSA / SW-MSA).

    Supports both regular and shifted-window attention via a cyclic-shift mask.

    Args:
        dim:         Channel dimension.
        window_size: Window spatial size (assumes square).
        num_heads:   Number of attention heads.
        qkv_bias:    If True, adds bias to Q, K, V projections.
    """

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Pre-compute relative position index
        coords = torch.stack(
            torch.meshgrid(
                torch.arange(window_size),
                torch.arange(window_size),
                indexing="ij",
            )
        )  # (2, M, M)
        coords_flat = torch.flatten(coords, 1)  # (2, M²)
        relative = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2, M², M²)
        relative = relative.permute(1, 2, 0).contiguous()             # (M², M², 2)
        relative[:, :, 0] += window_size - 1
        relative[:, :, 1] += window_size - 1
        relative[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", relative.sum(-1))

        self.qkv   = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj  = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x:    (num_windows*B, M², C)
            mask: Attention mask for shifted windows (optional).

        Returns:
            (num_windows*B, M², C)
        """
        BW, N, C = x.shape
        qkv = self.qkv(x).reshape(BW, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)                     # (BW, heads, N, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Relative position bias
        idx = self.relative_position_index.view(-1)
        bias = self.relative_position_bias_table[idx].view(N, N, -1)
        bias = bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        attn = attn + bias

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(BW // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.softmax(attn)
        x = (attn @ v).transpose(1, 2).reshape(BW, N, C)
        return self.proj(x)


class SwinTransformerLayer(nn.Module):
    """
    One Swin Transformer Layer (STL) with W-MSA or SW-MSA.

    Args:
        dim:         Channel dimension.
        input_size:  (H, W) of the feature map (needed for mask construction).
        window_size: Attention window size.
        num_heads:   Number of attention heads.
        shift:       If True, use cyclic-shift (SW-MSA); else W-MSA.
        mlp_ratio:   Expansion ratio of the MLP.
    """

    def __init__(
        self,
        dim: int,
        input_size: Tuple[int, int],
        window_size: int = 8,
        num_heads: int = 6,
        shift: bool = False,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.H, self.W = input_size
        self.window_size = window_size
        self.shift_size = window_size // 2 if shift else 0

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)

        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim),
        )

        # Compute attention mask for shifted windows
        if self.shift_size > 0:
            self._attn_mask = self._compute_attn_mask()
        else:
            self._attn_mask = None

    def _compute_attn_mask(self) -> torch.Tensor:
        """Create cyclic-shift attention mask."""
        H, W = self.H, self.W
        img_mask = torch.zeros(1, H, W, 1)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, hs, ws, :] = cnt
                cnt += 1

        mask_windows = _window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask    = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, H*W, C)

        Returns:
            (B, H*W, C)
        """
        H, W = self.H, self.W
        B, L, C = x.shape

        shortcut = x
        x = self.norm1(x).view(B, H, W, C)

        # Cyclic shift
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        # Partition into windows
        x_win = _window_partition(x, self.window_size)       # (nW*B, M, M, C)
        x_win = x_win.view(-1, self.window_size ** 2, C)

        # Attention
        mask = None
        if self._attn_mask is not None:
            mask = self._attn_mask.to(x_win.device)
        x_win = self.attn(x_win, mask=mask)

        # Reverse windows
        x_win = x_win.view(-1, self.window_size, self.window_size, C)
        x = _window_reverse(x_win, self.window_size, H, W)

        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        x = x.view(B, H * W, C)
        x = shortcut + x

        # MLP
        x = x + self.mlp(self.norm2(x))
        return x


class ResidualSwinTransformerBlock(nn.Module):
    """
    Residual Swin Transformer Block (RSTB).
    A stack of STLs with a residual Conv bypass.

    Args:
        dim:          Channel dim.
        input_size:   (H, W) feature map size.
        depth:        Number of STL layers (must be even for alternating W/SW-MSA).
        window_size:  Attention window size.
        num_heads:    Attention heads.
        mlp_ratio:    MLP expansion ratio.
    """

    def __init__(
        self,
        dim: int,
        input_size: Tuple[int, int],
        depth: int = 6,
        window_size: int = 8,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            SwinTransformerLayer(
                dim=dim,
                input_size=input_size,
                window_size=window_size,
                num_heads=num_heads,
                shift=(i % 2 == 1),   # alternate W-MSA / SW-MSA
                mlp_ratio=mlp_ratio,
            )
            for i in range(depth)
        ])
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Args:
            x: (B, H*W, C)
            H, W: spatial dimensions.

        Returns:
            (B, H*W, C)
        """
        residual = x
        for layer in self.layers:
            x = layer(x)
        # Conv residual (operates on spatial form)
        B, _, C = x.shape
        x_spatial = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        x_spatial = self.conv(x_spatial)
        x = x_spatial.permute(0, 2, 3, 1).view(B, H * W, C)
        return x + residual


# ---------------------------------------------------------------------------
# SwinIR Model
# ---------------------------------------------------------------------------

class SwinIR(BaseModel):
    """
    SwinIR Super-Resolution Model.

    Args:
        in_channels:  Input channels (1 for single-band SWIR).
        out_channels: Output channels.
        embed_dim:    Token embedding dimension (channel width).
        num_rstb:     Number of Residual Swin Transformer Blocks.
        rstb_depth:   STLs per RSTB block.
        window_size:  Attention window size. Input H,W must be divisible by this.
        num_heads:    Attention heads.
        mlp_ratio:    MLP hidden expansion ratio.
        scale_factor: Upscaling factor.
        input_size:   (H, W) expected LR patch size. Must be divisible by window_size.
    """

    model_name = "swinir"

    def __init__(
        self,
        in_channels:  int = 1,
        out_channels: int = 1,
        embed_dim:    int = 60,
        num_rstb:     int = 4,
        rstb_depth:   int = 6,
        window_size:  int = 8,
        num_heads:    int = 6,
        mlp_ratio:    float = 2.0,
        scale_factor: int = 4,
        input_size:   Tuple[int, int] = (64, 64),
    ) -> None:
        super().__init__()

        if input_size[0] % window_size != 0 or input_size[1] % window_size != 0:
            raise ValueError(
                f"input_size {input_size} must be divisible by window_size {window_size}."
            )

        self.window_size = window_size
        self.scale_factor = scale_factor
        H, W = input_size

        # ── Shallow feature extraction ────────────────────────────────────
        self.conv_first = nn.Conv2d(in_channels, embed_dim, 3, 1, 1)

        # ── Deep feature extraction: RSTB stack ───────────────────────────
        self.rstb_blocks = nn.ModuleList([
            ResidualSwinTransformerBlock(
                dim=embed_dim,
                input_size=(H, W),
                depth=rstb_depth,
                window_size=window_size,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
            )
            for _ in range(num_rstb)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)

        # ── Upsampling ────────────────────────────────────────────────────
        upsample = []
        num_ups = {2: 1, 4: 2, 8: 3}[scale_factor]
        for _ in range(num_ups):
            upsample += [
                nn.Conv2d(embed_dim, embed_dim * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.upsample = nn.Sequential(*upsample)
        self.conv_last = nn.Conv2d(embed_dim, out_channels, 3, 1, 1)

        self.initialize_weights()

        logger.info(
            "SwinIR | RSTB×%d depth×%d | win=%d | embed=%d | ×%d | params: %s",
            num_rstb, rstb_depth, window_size, embed_dim, scale_factor,
            f"{sum(p.numel() for p in self.parameters()):,}",
        )

    def _pad_to_window(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """Pad input so H and W are divisible by window_size."""
        _, _, H, W = x.shape
        ph = (self.window_size - H % self.window_size) % self.window_size
        pw = (self.window_size - W % self.window_size) % self.window_size
        if ph > 0 or pw > 0:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return x, H, W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: LR input  (B, in_channels, H, W) in [0, 1].

        Returns:
            SR output (B, out_channels, H*scale, W*scale).
        """
        x, H_orig, W_orig = self._pad_to_window(x)
        B, _, H, W = x.shape

        # Shallow features
        shallow = self.conv_first(x)               # (B, C, H, W)

        # Flatten for transformer: (B, H*W, C)
        feat = shallow.permute(0, 2, 3, 1).view(B, H * W, -1)

        # RSTB blocks
        for block in self.rstb_blocks:
            feat = block(feat, H, W)
        feat = self.norm(feat)

        # Reshape back and add residual from shallow
        feat = feat.view(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        feat = self.conv_after_body(feat) + shallow

        # Upsample
        feat = self.upsample(feat)
        out  = self.conv_last(feat)

        # Crop to original scale
        return out[:, :, :H_orig * self.scale_factor, :W_orig * self.scale_factor]


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------

def build_swinir_from_cfg(cfg) -> SwinIR:
    """
    Instantiate SwinIR from project OmegaConf config.

    Expected config section::

        model:
          name: "swinir"
          in_channels: 1
          out_channels: 1
          swinir:
            embed_dim: 60
            num_rstb: 4
            rstb_depth: 6
            window_size: 8
            num_heads: 6
            mlp_ratio: 2.0
            input_size: [64, 64]
    """
    mcfg = getattr(cfg.model, "swinir", None)
    input_size_raw = getattr(mcfg, "input_size", [64, 64]) if mcfg else [64, 64]
    input_size = (int(input_size_raw[0]), int(input_size_raw[1]))

    return SwinIR(
        in_channels  = int(cfg.model.in_channels),
        out_channels = int(cfg.model.out_channels),
        embed_dim    = int(getattr(mcfg, "embed_dim",   60)) if mcfg else 60,
        num_rstb     = int(getattr(mcfg, "num_rstb",     4)) if mcfg else 4,
        rstb_depth   = int(getattr(mcfg, "rstb_depth",   6)) if mcfg else 6,
        window_size  = int(getattr(mcfg, "window_size",  8)) if mcfg else 8,
        num_heads    = int(getattr(mcfg, "num_heads",     6)) if mcfg else 6,
        mlp_ratio    = float(getattr(mcfg, "mlp_ratio", 2.0)) if mcfg else 2.0,
        scale_factor = int(cfg.data.scale_factor),
        input_size   = input_size,
    )
