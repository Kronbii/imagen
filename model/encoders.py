"""
Ambient and Flash Encoders - UNet-style encoders with multi-scale feature outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class ConvBlock(nn.Module):
    """Basic convolutional block: Conv2D -> GroupNorm -> GELU"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        num_groups: int = 8,
    ):
        super().__init__()
        # Ensure num_groups divides out_channels
        num_groups = min(num_groups, out_channels)
        while out_channels % num_groups != 0:
            num_groups -= 1
        
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )
        self.norm = nn.GroupNorm(num_groups, out_channels)
        self.act = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class DoubleConvBlock(nn.Module):
    """Two consecutive ConvBlocks for feature extraction."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: Optional[int] = None,
    ):
        super().__init__()
        mid_channels = mid_channels or out_channels
        
        self.block = nn.Sequential(
            ConvBlock(in_channels, mid_channels),
            ConvBlock(mid_channels, out_channels),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownsampleBlock(nn.Module):
    """Downsampling block using strided convolution."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ):
        super().__init__()
        self.double_conv = DoubleConvBlock(in_channels, out_channels)
        self.downsample = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            features: Pre-downsampled features for skip connections
            downsampled: Downsampled features for next stage
        """
        features = self.double_conv(x)
        downsampled = self.downsample(features)
        return features, downsampled


class BaseEncoder(nn.Module):
    """
    Base UNet-style encoder with multi-scale feature outputs.
    Used as base class for both Ambient and Flash encoders.
    """
    
    def __init__(
        self,
        in_channels: int,
        base_channels: int = 64,
        num_levels: int = 4,
        embedding_dim: int = 512,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_levels = num_levels
        self.embedding_dim = embedding_dim
        
        # Initial projection
        self.input_proj = ConvBlock(in_channels, base_channels)
        
        # Encoder levels
        self.encoder_blocks = nn.ModuleList()
        channels = base_channels
        
        for level in range(num_levels):
            out_channels = min(channels * 2, 512)
            self.encoder_blocks.append(
                DownsampleBlock(channels, out_channels)
            )
            channels = out_channels
        
        # Bottleneck
        self.bottleneck = DoubleConvBlock(channels, channels)
        
        # Global average pooling and embedding projection
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.embedding_proj = nn.Sequential(
            nn.Linear(channels, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        
        # Store final channel count
        self.bottleneck_channels = channels
    
    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """
        Forward pass through encoder.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            bottleneck: Bottleneck features (B, C_bottle, H', W')
            skip_features: List of skip connection features at each level
            embedding: Global embedding vector (B, embedding_dim)
        """
        # Initial projection
        x = self.input_proj(x)
        
        # Encode through levels
        skip_features = []
        for block in self.encoder_blocks:
            skip, x = block(x)
            skip_features.append(skip)
        
        # Bottleneck
        bottleneck = self.bottleneck(x)
        
        # Global embedding
        pooled = self.global_pool(bottleneck).flatten(1)
        embedding = self.embedding_proj(pooled)
        
        return bottleneck, skip_features, embedding


class AmbientEncoder(BaseEncoder):
    """
    Encoder for ambient exposure stacks.
    Input: B × (3 × N_ambient) × H × W
    """
    
    def __init__(
        self,
        n_ambient: int = 5,
        base_channels: int = 64,
        num_levels: int = 4,
        embedding_dim: int = 512,
    ):
        # 3 channels per exposure × number of exposures
        in_channels = 3 * n_ambient
        super().__init__(
            in_channels=in_channels,
            base_channels=base_channels,
            num_levels=num_levels,
            embedding_dim=embedding_dim,
        )
        self.n_ambient = n_ambient


class FlashEncoder(BaseEncoder):
    """
    Encoder for flash exposure stacks.
    Input: B × (3 × N_flash) × H × W
    Extracts flash-only illumination patterns.
    If no flash available, should receive zeros.
    """
    
    def __init__(
        self,
        n_flash: int = 3,
        base_channels: int = 64,
        num_levels: int = 4,
        embedding_dim: int = 512,
    ):
        # 3 channels per exposure × number of exposures
        in_channels = 3 * n_flash
        super().__init__(
            in_channels=in_channels,
            base_channels=base_channels,
            num_levels=num_levels,
            embedding_dim=embedding_dim,
        )
        self.n_flash = n_flash


class DynamicEncoder(nn.Module):
    """
    Dynamic encoder that handles variable number of input exposures.
    Uses a shared per-exposure encoder followed by attention-based aggregation.
    """
    
    def __init__(
        self,
        max_exposures: int = 6,
        base_channels: int = 64,
        num_levels: int = 4,
        embedding_dim: int = 512,
    ):
        super().__init__()
        
        self.max_exposures = max_exposures
        self.base_channels = base_channels
        self.num_levels = num_levels
        self.embedding_dim = embedding_dim
        
        # Per-exposure feature extractor (shared weights)
        self.exposure_encoder = BaseEncoder(
            in_channels=3,  # Single RGB exposure
            base_channels=base_channels,
            num_levels=num_levels,
            embedding_dim=embedding_dim,
        )
        
        # Attention mechanism for aggregating multiple exposures
        self.bottleneck_channels = self.exposure_encoder.bottleneck_channels
        
        # Cross-exposure attention at bottleneck
        self.bottleneck_attention = nn.MultiheadAttention(
            embed_dim=self.bottleneck_channels,
            num_heads=8,
            batch_first=True,
        )
        
        # Skip attention for each level
        self.skip_attentions = nn.ModuleList()
        channels = base_channels
        for level in range(num_levels):
            out_channels = min(channels * 2, 512)
            self.skip_attentions.append(
                nn.MultiheadAttention(
                    embed_dim=out_channels,
                    num_heads=min(8, out_channels // 8),
                    batch_first=True,
                )
            )
            channels = out_channels
        
        # Embedding aggregation
        self.embedding_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=8,
            batch_first=True,
        )
    
    def forward(
        self,
        x: torch.Tensor,
        num_exposures: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """
        Forward pass with dynamic number of exposures.
        
        Args:
            x: Input tensor of shape (B, 3*N, H, W) or (B, N, 3, H, W)
            num_exposures: Number of valid exposures (if less than max)
            
        Returns:
            bottleneck: Aggregated bottleneck features
            skip_features: List of aggregated skip features
            embedding: Aggregated global embedding
        """
        B = x.shape[0]
        
        # Reshape if needed: (B, 3*N, H, W) -> (B, N, 3, H, W)
        if x.dim() == 4:
            C = x.shape[1]
            N = C // 3
            H, W = x.shape[2], x.shape[3]
            x = x.view(B, N, 3, H, W)
        else:
            N = x.shape[1]
            H, W = x.shape[3], x.shape[4]
        
        num_exposures = num_exposures or N
        
        # Process each exposure
        all_bottlenecks = []
        all_skips = [[] for _ in range(self.num_levels)]
        all_embeddings = []
        
        for i in range(num_exposures):
            exposure = x[:, i]  # (B, 3, H, W)
            bottleneck, skips, embedding = self.exposure_encoder(exposure)
            
            all_bottlenecks.append(bottleneck)
            for level, skip in enumerate(skips):
                all_skips[level].append(skip)
            all_embeddings.append(embedding)
        
        # Aggregate bottlenecks using attention
        # Reshape for attention: (B, N, C, H, W) -> (B*H*W, N, C)
        bottleneck_stack = torch.stack(all_bottlenecks, dim=1)  # (B, N, C, H', W')
        Bn, Nn, Cn, Hn, Wn = bottleneck_stack.shape
        bottleneck_flat = bottleneck_stack.permute(0, 3, 4, 1, 2).reshape(Bn * Hn * Wn, Nn, Cn)
        
        agg_bottleneck, _ = self.bottleneck_attention(
            bottleneck_flat, bottleneck_flat, bottleneck_flat
        )
        agg_bottleneck = agg_bottleneck.mean(dim=1)  # (B*H*W, C)
        agg_bottleneck = agg_bottleneck.reshape(Bn, Hn, Wn, Cn).permute(0, 3, 1, 2)
        
        # Aggregate skip features
        agg_skips = []
        for level, (skip_list, attn) in enumerate(zip(all_skips, self.skip_attentions)):
            skip_stack = torch.stack(skip_list, dim=1)  # (B, N, C, H, W)
            Bs, Ns, Cs, Hs, Ws = skip_stack.shape
            skip_flat = skip_stack.permute(0, 3, 4, 1, 2).reshape(Bs * Hs * Ws, Ns, Cs)
            
            agg_skip, _ = attn(skip_flat, skip_flat, skip_flat)
            agg_skip = agg_skip.mean(dim=1)
            agg_skip = agg_skip.reshape(Bs, Hs, Ws, Cs).permute(0, 3, 1, 2)
            agg_skips.append(agg_skip)
        
        # Aggregate embeddings
        embedding_stack = torch.stack(all_embeddings, dim=1)  # (B, N, D)
        agg_embedding, _ = self.embedding_attention(
            embedding_stack, embedding_stack, embedding_stack
        )
        agg_embedding = agg_embedding.mean(dim=1)  # (B, D)
        
        return agg_bottleneck, agg_skips, agg_embedding

