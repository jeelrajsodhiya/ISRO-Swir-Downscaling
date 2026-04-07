"""
src/models/usrcn.py
===================
Purpose:
    U-SRCN (U-Net Super-Resolution Convolutional Network with Attention).
    An advanced architecture integrating U-Net's multi-scale structural 
    consistency with deep residual learning and spatial Self-Attention.

Architecture:
    Input (H×W)
        │
    [Stem] → (Residual paths down)
        ↓
    [Encoder Blocks] (use ResidualBlocks for identity mappings)
        ↓
    [Bottleneck] (Deep feature extraction & Spatial Self-Attention)
        ↑
    [Decoder Blocks] (Upsample & fuse with Skip connections)
        ↑
    [Head]
        │
    Output = Output + Input (Residual Learning)

Key properties:
    • Employs ResidualBlocks to preserve spatial details at every level.
    • Interleaved SelfAttention block at the bottleneck (mid-resolution)
      to capture global contextual patterns without exploding VRAM.
    • Configurable lightweight mode scaling down filter depths.
"""

from __future__ import annotations
from typing import List

import torch
import torch.nn as nn

from .base_model import BaseModel
from .blocks import (
    ResidualBlock,
    ConvBlock,
    DownsampleBlock,
    UpsampleBlock,
)
from .attention import SelfAttention


class _USRCNEncoderBlock(nn.Module):
    """
    One encoder stage: Downsample -> ResidualBlock.
    """
    def __init__(self, in_channels: int, out_channels: int, downsample: bool = True):
        super().__init__()
        self.downsample_flag = downsample
        
        self.down = DownsampleBlock(in_channels, in_channels, mode="strided") if downsample else nn.Identity()
        
        # Identity connections preserved via ResidualBlock
        self.res_block = ResidualBlock(
            channels=out_channels, 
            kernel_size=3,
            use_bn=False,
            res_scale=1.0
        )
        
        # Transition conv if ch count changes
        self.transition = ConvBlock(in_channels, out_channels, kernel_size=1, use_bn=False) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor):
        if self.downsample_flag:
            skip = x
            x = self.down(x)
            x = self.transition(x)
            x = self.res_block(x)
            return skip, x
        else:
            x = self.transition(x)
            x = self.res_block(x)
            return x, x


class _USRCNDecoderBlock(nn.Module):
    """
    One decoder stage: Upsample -> Concat Skip -> ResidualBlock.
    """
    def __init__(
        self, 
        in_channels: int, 
        skip_channels: int, 
        out_channels: int, 
        upsample_mode: str = "pixelshuffle"
    ):
        super().__init__()
        
        self.up = UpsampleBlock(
            in_channels, in_channels, scale=2, mode=upsample_mode, use_bn=False
        )
        
        fused = in_channels + skip_channels
        self.transition = ConvBlock(fused, out_channels, kernel_size=1, use_bn=False)
        
        self.res_block = ResidualBlock(
            channels=out_channels,
            kernel_size=3,
            use_bn=False,
            res_scale=1.0
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        
        dh = skip.shape[2] - x.shape[2]
        dw = skip.shape[3] - x.shape[3]
        if dh > 0 or dw > 0:
            x = nn.functional.pad(x, [0, dw, 0, dh], mode="replicate")
            
        x = torch.cat([skip, x], dim=1)
        x = self.transition(x)
        x = self.res_block(x)
        return x


class USRCN(BaseModel):
    """
    Advanced U-SRCN architecture mapping self-attention with residual paths.
    
    Args:
        in_channels: Input channels (1 for SWIR).
        out_channels: Output channels (1).
        base_filters: Base width. Reduced by half if lightweight=True.
        depth: Number of stages in encoder/decoder.
        use_attention: Toggle Spatial Self-Attention presence.
        lightweight: Halves filters dynamically for faster training.
        upsample_mode: 'interpolate' or 'pixelshuffle'.
        residual_learning: If true learns global Residual (Output + Input).
    """
    
    model_name = "usrcn"
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_filters: int = 64,
        depth: int = 3,
        use_attention: bool = True,
        lightweight: bool = False,
        upsample_mode: str = "pixelshuffle",
        residual_learning: bool = True,
    ):
        super().__init__()
        
        if lightweight:
            base_filters = max(base_filters // 2, 16)
            
        self.depth = depth
        self.residual_learning = residual_learning
        
        # Channel scaling logic [base, base*2, base*4...]
        enc_ch: List[int] = [base_filters * (2 ** i) for i in range(depth + 1)]
        
        # 1. Stem
        self.stem = _USRCNEncoderBlock(in_channels, enc_ch[0], downsample=False)
        
        # 2. Encoder blocks
        self.encoders = nn.ModuleList([
            _USRCNEncoderBlock(enc_ch[i], enc_ch[i+1], downsample=True)
            for i in range(depth)
        ])
        
        # 3. Bottleneck (Deep feature extraction + Optional Self-Attention)
        bn_ch = enc_ch[-1]
        
        bn_layers = [
            ResidualBlock(bn_ch, use_bn=False),
            ResidualBlock(bn_ch, use_bn=False)
        ]
        
        if use_attention:
            # Self-Attention at mid-resolution (deepest layer) avoids extreme NxN matrices.
            bn_layers.append(SelfAttention(bn_ch))
            
        self.bottleneck = nn.Sequential(*bn_layers)
        
        # 4. Decoder blocks
        self.decoders = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            self.decoders.append(
                _USRCNDecoderBlock(
                    in_channels=enc_ch[i+1],
                    skip_channels=enc_ch[i],
                    out_channels=enc_ch[i],
                    upsample_mode=upsample_mode
                )
            )
            
        # 5. Head
        self.head = ConvBlock(enc_ch[0], out_channels, kernel_size=3, use_bn=False, activation=None)
        
        self.initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        # Encoder
        stem_skip, x = self.stem(x)
        enc_skips = [stem_skip]
        
        for enc in self.encoders:
            skip, x = enc(x)
            enc_skips.append(skip)
            
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder
        for i, dec in enumerate(self.decoders):
            skip = enc_skips[-(i + 1)]
            x = dec(x, skip)
            
        x = self.head(x)
        
        if self.residual_learning:
            return identity + x
        return x


def build_usrcn_from_cfg(cfg) -> USRCN:
    u = cfg.model.get("usrcn", {})
    return USRCN(
        in_channels=cfg.model.in_channels,
        out_channels=cfg.model.out_channels,
        base_filters=cfg.model.get("base_filters", 64),
        depth=u.get("depth", 3),
        use_attention=u.get("use_attention", True),
        lightweight=u.get("lightweight", False),
        upsample_mode=u.get("upsample_mode", "pixelshuffle"),
        residual_learning=u.get("residual_learning", True)
    )
