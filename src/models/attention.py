"""
src/models/attention.py
=======================
Self-Attention implementation matching research-level (Non-Local Neural Networks)
spatial attention capabilities.

Provides global context across the entire feature map, allowing the model
to use distant structural information to reconstruct the local patch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """
    Self-Attention (Non-local) block for spatial feature interaction.
    
    Computes a dense interaction map between all spatial locations in a feature
    tensor. To manage VRAM and compute, it uses 1x1 convolutions to project
    the input into lower dimensional Key (f) and Query (g) spaces, computing
    an N x N attention matrix, where N = H * W.
    
    The output is recombined with the input via a learnable scale parameter (gamma).
    
    Reference: 
    Wang et al., "Non-local Neural Networks", CVPR 2018.
    Zhang et al., "Self-Attention Generative Adversarial Networks", ICML 2019.
    """

    def __init__(self, in_channels: int):
        super().__init__()
        
        # Squeeze channels by 8 for Query (f) and Key (g) to save compute
        query_key_channels = max(in_channels // 8, 1)

        self.query_conv = nn.Conv2d(in_channels, query_key_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, query_key_channels, kernel_size=1)
        
        # Value (h) maintains half channels to save compute or full.
        # We will use full or half. Using full channels for Value ensures no information loss.
        # However, many implementations use half. Let's use full channels for h as requested.
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        
        # Learnable scale parameter to balance attention vs local features
        # Initialized to zero so it acts as an identity mapping initially
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, C, H, W)
            
        Returns:
            Output tensor of shape (B, C, H, W) -> x + gamma * attention(x)
        """
        B, C, H, W = x.shape
        N = H * W
        
        # 1. Query: f(x) -> (B, C', N) -> Transpose to (B, N, C')
        query = self.query_conv(x).view(B, -1, N).permute(0, 2, 1)  
        
        # 2. Key: g(x) -> (B, C', N)
        key = self.key_conv(x).view(B, -1, N) 
        
        # 3. Compute Attention Map -> (B, N, N)
        # energy = query @ key (B, N, C') @ (B, C', N) -> (B, N, N)
        energy = torch.bmm(query, key)
        attention = F.softmax(energy, dim=-1)
        
        # 4. Value: h(x) -> (B, C, N) -> Transpose to (B, N, C) for multiplication
        value = self.value_conv(x).view(B, -1, N).permute(0, 2, 1) 
        
        # 5. Output: attention @ value -> (B, N, N) @ (B, N, C) -> (B, N, C)
        out = torch.bmm(attention, value)
        
        # Transpose back and reshape -> (B, C, N) -> (B, C, H, W)
        out = out.permute(0, 2, 1).view(B, C, H, W)
        
        # 6. Apply learnable gamma and residual connection
        return (self.gamma * out) + x
