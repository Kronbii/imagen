"""
UNet Decoder with skip connections from both ambient and flash encoders.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional

from .fusion import GatedFusion


class ConvBlock(nn.Module):
    """Basic convolutional block: Conv2D -> GroupNorm -> GELU"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
    ):
        super().__init__()
        num_groups = min(8, out_channels)
        while out_channels % num_groups != 0:
            num_groups -= 1
        
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False
        )
        self.norm = nn.GroupNorm(num_groups, out_channels)
        self.act = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class UpsampleBlock(nn.Module):
    """
    Upsampling block for decoder.
    Upsample -> Concatenate skips -> Conv -> Norm -> GELU
    """
    
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_bilinear: bool = True,
    ):
        super().__init__()
        
        self.use_bilinear = use_bilinear
        
        if use_bilinear:
            self.upsample = nn.Upsample(
                scale_factor=2,
                mode='bilinear',
                align_corners=False
            )
            # After concatenation: in_channels + skip_channels
            self.conv = nn.Sequential(
                ConvBlock(in_channels + skip_channels, out_channels),
                ConvBlock(out_channels, out_channels),
            )
        else:
            self.upsample = nn.ConvTranspose2d(
                in_channels, in_channels,
                kernel_size=2, stride=2
            )
            self.conv = nn.Sequential(
                ConvBlock(in_channels + skip_channels, out_channels),
                ConvBlock(out_channels, out_channels),
            )
    
    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Decoder features from previous level (B, C, H, W)
            skip: Skip connection features (B, C_skip, 2H, 2W)
            
        Returns:
            Upsampled and fused features
        """
        x = self.upsample(x)
        
        # Handle size mismatch due to odd dimensions
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x, size=skip.shape[2:],
                mode='bilinear', align_corners=False
            )
        
        # Concatenate and convolve
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        
        return x


class UNetDecoder(nn.Module):
    """
    UNet decoder with skip connections from both ambient and flash encoders.
    Applies gating to flash skips to prevent flash artifact leakage.
    """
    
    def __init__(
        self,
        bottleneck_channels: int,
        skip_channels: List[int],
        base_channels: int = 64,
        out_channels: int = 3,
        use_bilinear: bool = True,
    ):
        """
        Args:
            bottleneck_channels: Number of channels in bottleneck
            skip_channels: List of channel counts for skip connections
                           (from deepest to shallowest)
            base_channels: Base number of channels for decoder
            out_channels: Output channels (3 for RGB)
            use_bilinear: Use bilinear upsampling (vs ConvTranspose2d)
        """
        super().__init__()
        
        self.num_levels = len(skip_channels)
        
        # Reverse skip channels (decoder goes from deep to shallow)
        skip_channels_rev = list(reversed(skip_channels))
        
        # Flash skip gating modules (to prevent artifact leakage)
        self.flash_gates = nn.ModuleList([
            GatedFusion(ch) for ch in skip_channels_rev
        ])
        
        # Decoder blocks
        self.decoder_blocks = nn.ModuleList()
        
        in_ch = bottleneck_channels
        for i, skip_ch in enumerate(skip_channels_rev):
            # Skip features are fused: ambient + gated flash (same channels)
            fused_skip_ch = skip_ch
            
            # Determine output channels
            if i < self.num_levels - 1:
                out_ch = skip_channels_rev[i + 1]
            else:
                out_ch = base_channels
            
            self.decoder_blocks.append(
                UpsampleBlock(
                    in_channels=in_ch,
                    skip_channels=fused_skip_ch,
                    out_channels=out_ch,
                    use_bilinear=use_bilinear,
                )
            )
            in_ch = out_ch
        
        # Final convolution to output channels
        self.final_conv = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
        )
        
        self.out_channels = out_channels
    
    def forward(
        self,
        bottleneck: torch.Tensor,
        ambient_skips: List[torch.Tensor],
        flash_skips: List[torch.Tensor],
        flash_available: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Decode fused features to output image.
        
        Args:
            bottleneck: Fused bottleneck features (B, C, H, W)
            ambient_skips: List of ambient encoder skips (shallow to deep)
            flash_skips: List of flash encoder skips (shallow to deep)
            flash_available: Optional mask (B,) indicating which samples have flash
            
        Returns:
            output: Decoded output image (B, 3, H_out, W_out)
            skip_gates: List of gate values at each level (for monitoring)
        """
        # Reverse skips (decoder needs deep to shallow)
        ambient_skips_rev = list(reversed(ambient_skips))
        flash_skips_rev = list(reversed(flash_skips))
        
        x = bottleneck
        skip_gates = []
        
        for i, (block, gate_module) in enumerate(
            zip(self.decoder_blocks, self.flash_gates)
        ):
            # Fuse ambient and gated flash skips
            a_skip = ambient_skips_rev[i]
            f_skip = flash_skips_rev[i]
            
            fused_skip, gate = gate_module(a_skip, f_skip, flash_available)
            skip_gates.append(gate)
            
            # Decode
            x = block(x, fused_skip)
        
        # Final output
        output = self.final_conv(x)
        
        return output, skip_gates


class ResidualUNetDecoder(nn.Module):
    """
    UNet decoder with residual connections and attention.
    Enhanced version for better gradient flow.
    """
    
    def __init__(
        self,
        bottleneck_channels: int,
        skip_channels: List[int],
        base_channels: int = 64,
        out_channels: int = 3,
        use_bilinear: bool = True,
    ):
        super().__init__()
        
        self.num_levels = len(skip_channels)
        skip_channels_rev = list(reversed(skip_channels))
        
        # Flash skip gating
        self.flash_gates = nn.ModuleList([
            GatedFusion(ch) for ch in skip_channels_rev
        ])
        
        # Decoder blocks with residual connections
        self.decoder_blocks = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        
        in_ch = bottleneck_channels
        for i, skip_ch in enumerate(skip_channels_rev):
            fused_skip_ch = skip_ch
            
            if i < self.num_levels - 1:
                out_ch = skip_channels_rev[i + 1]
            else:
                out_ch = base_channels
            
            self.decoder_blocks.append(
                UpsampleBlock(
                    in_channels=in_ch,
                    skip_channels=fused_skip_ch,
                    out_channels=out_ch,
                    use_bilinear=use_bilinear,
                )
            )
            
            # Residual path (1x1 conv + upsample)
            self.residual_convs.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1),
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
                    if use_bilinear else
                    nn.ConvTranspose2d(out_ch, out_ch, kernel_size=2, stride=2)
                )
            )
            
            in_ch = out_ch
        
        # Self-attention at mid-resolution
        # Calculate the output channels at mid_level (same logic as in the loop above)
        mid_level = self.num_levels // 2
        if mid_level < self.num_levels - 1:
            mid_channels = skip_channels_rev[mid_level + 1]
        else:
            mid_channels = base_channels
        self.mid_attention = SelfAttentionBlock(mid_channels)
        self.attention_level = mid_level
        
        # Final convolution
        self.final_conv = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
        )
        
        self.out_channels = out_channels
    
    def forward(
        self,
        bottleneck: torch.Tensor,
        ambient_skips: List[torch.Tensor],
        flash_skips: List[torch.Tensor],
        flash_available: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Forward pass with residual connections."""
        
        ambient_skips_rev = list(reversed(ambient_skips))
        flash_skips_rev = list(reversed(flash_skips))
        
        x = bottleneck
        skip_gates = []
        
        for i, (block, res_conv, gate_module) in enumerate(
            zip(self.decoder_blocks, self.residual_convs, self.flash_gates)
        ):
            # Fuse skips
            a_skip = ambient_skips_rev[i]
            f_skip = flash_skips_rev[i]
            fused_skip, gate = gate_module(a_skip, f_skip, flash_available)
            skip_gates.append(gate)
            
            # Residual path
            residual = res_conv(x)
            
            # Main path
            x = block(x, fused_skip)
            
            # Handle size mismatch
            if residual.shape[2:] != x.shape[2:]:
                residual = F.interpolate(
                    residual, size=x.shape[2:],
                    mode='bilinear', align_corners=False
                )
            
            # Add residual
            x = x + residual
            
            # Apply attention at mid-level
            if i == self.attention_level:
                x = self.mid_attention(x)
        
        output = self.final_conv(x)
        
        return output, skip_gates


class SelfAttentionBlock(nn.Module):
    """Self-attention block for decoder."""
    
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        
        self.num_heads = min(num_heads, channels // 8)
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=self.num_heads,
            batch_first=True,
        )
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # Normalize
        x_norm = self.norm(x)
        
        # Reshape for attention
        x_flat = x_norm.flatten(2).permute(0, 2, 1)  # (B, H*W, C)
        
        # Self-attention
        attended, _ = self.attention(x_flat, x_flat, x_flat)
        
        # Reshape back
        attended = attended.permute(0, 2, 1).reshape(B, C, H, W)
        
        # Project and residual
        return x + self.proj(attended)

