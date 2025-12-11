"""
Gating and Fusion modules for combining ambient and flash features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class GatingModule(nn.Module):
    """
    Learned gating mechanism for flash features.
    Produces sigmoid gates to modulate flash features before fusion.
    
    gate = sigmoid(Conv(flash_features))
    output = gate * flash_features
    """
    
    def __init__(self, channels: int):
        super().__init__()
        
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
    
    def forward(
        self,
        flash_features: torch.Tensor,
        flash_available: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply gating to flash features.
        
        Args:
            flash_features: Flash encoder features (B, C, H, W)
            flash_available: Optional mask (B,) indicating which samples have flash
            
        Returns:
            gated_features: Gated flash features
            gate: The gate values for visualization/debugging
        """
        gate = self.gate_conv(flash_features)
        gated_features = gate * flash_features
        
        # Zero out features for samples without flash
        if flash_available is not None:
            mask = flash_available.view(-1, 1, 1, 1).float()
            gated_features = gated_features * mask
            gate = gate * mask
        
        return gated_features, gate


class GatedFusion(nn.Module):
    """
    Gated fusion module for combining ambient and flash features.
    
    fused = ambient_features + gate * flash_features
    """
    
    def __init__(self, channels: int):
        super().__init__()
        
        self.gating = GatingModule(channels)
        
        # Optional feature refinement after fusion
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
            nn.GELU(),
        )
    
    def forward(
        self,
        ambient_features: torch.Tensor,
        flash_features: torch.Tensor,
        flash_available: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fuse ambient and gated flash features.
        
        Args:
            ambient_features: Ambient encoder features (B, C, H, W)
            flash_features: Flash encoder features (B, C, H, W)
            flash_available: Optional mask (B,) indicating which samples have flash
            
        Returns:
            fused: Fused features
            gate: Gate values for monitoring
        """
        gated_flash, gate = self.gating(flash_features, flash_available)
        fused = ambient_features + gated_flash
        fused = self.refine(fused)
        
        return fused, gate


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention based fusion module.
    Ambient features attend to flash features for more sophisticated fusion.
    """
    
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        
        self.num_heads = min(num_heads, channels // 8)
        
        self.norm_ambient = nn.GroupNorm(min(8, channels), channels)
        self.norm_flash = nn.GroupNorm(min(8, channels), channels)
        
        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=self.num_heads,
            batch_first=True,
        )
        
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)
    
    def forward(
        self,
        ambient_features: torch.Tensor,
        flash_features: torch.Tensor,
        flash_available: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Cross-attention fusion.
        
        Args:
            ambient_features: (B, C, H, W)
            flash_features: (B, C, H, W)
            flash_available: Optional (B,) mask
            
        Returns:
            fused: Fused features
            attention_weights: Attention weights for visualization
        """
        B, C, H, W = ambient_features.shape
        
        # Normalize
        ambient_norm = self.norm_ambient(ambient_features)
        flash_norm = self.norm_flash(flash_features)
        
        # Reshape for attention: (B, C, H, W) -> (B, H*W, C)
        ambient_flat = ambient_norm.flatten(2).permute(0, 2, 1)
        flash_flat = flash_norm.flatten(2).permute(0, 2, 1)
        
        # Cross-attention: ambient queries, flash keys/values
        attended, attn_weights = self.attention(
            ambient_flat, flash_flat, flash_flat
        )
        
        # Reshape back: (B, H*W, C) -> (B, C, H, W)
        attended = attended.permute(0, 2, 1).reshape(B, C, H, W)
        
        # Apply gating
        gate = self.gate(flash_features)
        if flash_available is not None:
            mask = flash_available.view(-1, 1, 1, 1).float()
            gate = gate * mask
        
        attended = gate * attended
        
        # Residual connection with ambient
        fused = ambient_features + self.proj_out(attended)
        
        return fused, gate


class FusionBottleneck(nn.Module):
    """
    Fusion bottleneck module.
    Concatenates ambient and flash bottleneck features,
    applies gated attention, and produces fused bottleneck tensor.
    """
    
    def __init__(
        self,
        ambient_channels: int,
        flash_channels: int,
        out_channels: int,
        use_cross_attention: bool = True,
    ):
        super().__init__()
        
        self.use_cross_attention = use_cross_attention
        
        # Project to common dimension if needed
        self.ambient_proj = nn.Conv2d(ambient_channels, out_channels, kernel_size=1) \
            if ambient_channels != out_channels else nn.Identity()
        self.flash_proj = nn.Conv2d(flash_channels, out_channels, kernel_size=1) \
            if flash_channels != out_channels else nn.Identity()
        
        # Gated fusion
        if use_cross_attention:
            self.fusion = CrossAttentionFusion(out_channels)
        else:
            self.fusion = GatedFusion(out_channels)
        
        # Bottleneck processing after fusion
        self.bottleneck = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.GELU(),
        )
    
    def forward(
        self,
        ambient_bottleneck: torch.Tensor,
        flash_bottleneck: torch.Tensor,
        flash_available: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fuse ambient and flash bottleneck features.
        
        Args:
            ambient_bottleneck: Ambient encoder bottleneck (B, C_a, H, W)
            flash_bottleneck: Flash encoder bottleneck (B, C_f, H, W)
            flash_available: Optional mask (B,)
            
        Returns:
            fused_bottleneck: Fused features for decoder
            gate: Gate values for monitoring
        """
        # Project to common dimension
        ambient = self.ambient_proj(ambient_bottleneck)
        flash = self.flash_proj(flash_bottleneck)
        
        # Fuse with gating
        fused, gate = self.fusion(ambient, flash, flash_available)
        
        # Additional bottleneck processing
        fused = self.bottleneck(fused)
        
        return fused, gate


class MultiScaleSkipFusion(nn.Module):
    """
    Fuses skip connections from ambient and flash encoders at multiple scales.
    Applies gating to flash skips to prevent flash artifact leakage.
    """
    
    def __init__(self, channel_list: List[int]):
        """
        Args:
            channel_list: List of channel counts at each skip level
        """
        super().__init__()
        
        self.gated_fusions = nn.ModuleList([
            GatedFusion(channels) for channels in channel_list
        ])
    
    def forward(
        self,
        ambient_skips: List[torch.Tensor],
        flash_skips: List[torch.Tensor],
        flash_available: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Fuse skip connections at all levels.
        
        Args:
            ambient_skips: List of ambient encoder skip features
            flash_skips: List of flash encoder skip features
            flash_available: Optional mask (B,)
            
        Returns:
            fused_skips: List of fused skip features
            gates: List of gate values at each level
        """
        fused_skips = []
        gates = []
        
        for fusion, a_skip, f_skip in zip(
            self.gated_fusions, ambient_skips, flash_skips
        ):
            fused, gate = fusion(a_skip, f_skip, flash_available)
            fused_skips.append(fused)
            gates.append(gate)
        
        return fused_skips, gates

