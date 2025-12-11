"""
Flambient Fusion Model - Complete assembled model.
Multi-stream neural network for fusing ambient and flash exposure stacks.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional, List, Dict, Any

from .encoders import AmbientEncoder, FlashEncoder
from .fusion import FusionBottleneck, MultiScaleSkipFusion
from .decoder import UNetDecoder, ResidualUNetDecoder
from .hdrnet import HDRNetToneMapper, MultiScaleHDRNet


class FlambientFusionModel(nn.Module):
    """
    Complete Flambient Fusion Model for indoor real estate photography.
    
    Fuses ambient exposure stacks (3-5 linear PNGs) and flash exposure stacks
    (1-6 linear PNGs) to produce a final, high-quality image matching the
    style of studio post-production.
    
    Architecture:
        (A) Ambient Encoder - UNet-style encoder for ambient stack
        (B) Flash Encoder - Identical structure, separate weights
        (C) Fusion Bottleneck - Gated attention fusion
        (D) UNet Decoder - With skip connections from both encoders
        (E) HDRNet Tone Mapper - Global tone mapping head
    
    Args:
        n_ambient: Number of ambient exposures (3-5)
        n_flash: Number of flash exposures (1-6)
        base_channels: Base number of feature channels
        num_levels: Number of encoder/decoder levels
        embedding_dim: Dimension of global embeddings
        tone_grid: Resolution of tone mapping grid (16 or 32)
        use_residual_decoder: Use residual decoder with attention
        use_multiscale_hdr: Use multi-scale HDRNet
        use_cross_attention_fusion: Use cross-attention in bottleneck
    """
    
    def __init__(
        self,
        n_ambient: int = 5,
        n_flash: int = 3,
        base_channels: int = 64,
        num_levels: int = 4,
        embedding_dim: int = 512,
        tone_grid: int = 16,
        use_residual_decoder: bool = True,
        use_multiscale_hdr: bool = False,
        use_cross_attention_fusion: bool = True,
    ):
        super().__init__()
        
        self.n_ambient = n_ambient
        self.n_flash = n_flash
        self.base_channels = base_channels
        self.num_levels = num_levels
        self.embedding_dim = embedding_dim
        self.tone_grid = tone_grid
        
        # ===== (A) Ambient Encoder =====
        self.ambient_encoder = AmbientEncoder(
            n_ambient=n_ambient,
            base_channels=base_channels,
            num_levels=num_levels,
            embedding_dim=embedding_dim,
        )
        
        # ===== (B) Flash Encoder =====
        self.flash_encoder = FlashEncoder(
            n_flash=n_flash,
            base_channels=base_channels,
            num_levels=num_levels,
            embedding_dim=embedding_dim,
        )
        
        # Get channel dimensions
        bottleneck_channels = self.ambient_encoder.bottleneck_channels
        skip_channels = self._get_skip_channels(base_channels, num_levels)
        
        # ===== (C) Fusion Bottleneck =====
        self.fusion_bottleneck = FusionBottleneck(
            ambient_channels=bottleneck_channels,
            flash_channels=bottleneck_channels,
            out_channels=bottleneck_channels,
            use_cross_attention=use_cross_attention_fusion,
        )
        
        # Skip connection fusion
        self.skip_fusion = MultiScaleSkipFusion(skip_channels)
        
        # ===== (D) UNet Decoder =====
        DecoderClass = ResidualUNetDecoder if use_residual_decoder else UNetDecoder
        self.decoder = DecoderClass(
            bottleneck_channels=bottleneck_channels,
            skip_channels=skip_channels,
            base_channels=base_channels,
            out_channels=3,
            use_bilinear=True,
        )
        
        # ===== (E) HDRNet Tone Mapping Head =====
        if use_multiscale_hdr:
            self.tone_mapper = MultiScaleHDRNet(
                embedding_dim=embedding_dim,
                hidden_dim=256,
                grid_sizes=(8, tone_grid, tone_grid * 2),
                num_channels=3,
            )
        else:
            self.tone_mapper = HDRNetToneMapper(
                embedding_dim=embedding_dim,
                hidden_dim=256,
                grid_size=tone_grid,
                num_channels=3,
                use_bilateral=False,
            )
        
        # ===== Metadata Hooks (V2) =====
        # Placeholders for future metadata integration
        self.metadata_proj = nn.Linear(2, embedding_dim)  # flash_available, lights_on
    
    def _get_skip_channels(self, base_channels: int, num_levels: int) -> List[int]:
        """Calculate skip connection channel counts at each level."""
        channels = []
        ch = base_channels
        for _ in range(num_levels):
            ch = min(ch * 2, 512)
            channels.append(ch)
        return channels
    
    def _process_metadata(
        self,
        flash_available: Optional[torch.Tensor],
        lights_on: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process metadata flags (V2 hook).
        
        Args:
            flash_available: (B,) tensor or None
            lights_on: (B,) tensor or None
            batch_size: Batch size
            device: Target device
            
        Returns:
            flash_available: Processed flash flag
            metadata_embedding: Metadata embedding (unused in V1)
        """
        # Default: assume flash is available
        if flash_available is None:
            flash_available = torch.ones(batch_size, device=device)
        else:
            flash_available = flash_available.to(device).float()
        
        # Default: assume lights are on
        if lights_on is None:
            lights_on = torch.ones(batch_size, device=device)
        else:
            lights_on = lights_on.to(device).float()
        
        # Create metadata embedding (V2 hook - currently unused)
        metadata = torch.stack([flash_available, lights_on], dim=1)
        metadata_embedding = self.metadata_proj(metadata)
        
        return flash_available, metadata_embedding
    
    def forward(
        self,
        ambient_stack: torch.Tensor,
        flash_stack: torch.Tensor,
        flash_available: Optional[torch.Tensor] = None,
        lights_on: Optional[torch.Tensor] = None,
        flash_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through the complete model.
        
        Args:
            ambient_stack: Ambient exposure stack (B, 3*N_ambient, H, W)
            flash_stack: Flash exposure stack (B, 3*max_flash, H, W)
                         Padded to max_flash_frames with zeros
            flash_available: Optional (B,) mask indicating flash availability (0/1)
            lights_on: Optional (B,) flag indicating if room lights are on (0/1)
            flash_mask: Optional (3*max_flash,) mask indicating valid flash channels
                       1 for valid frames, 0 for padded channels
            
        Returns:
            final: Final tone-mapped output (B, 3, H, W)
            base_linear: Base linear RGB output before tone mapping (B, 3, H, W)
            tone_map: Dictionary with tone mapping info:
                - 'a': Scale map (B, 3, H, W)
                - 'b': Offset map (B, 3, H, W)
                - 'bottleneck_gate': Bottleneck fusion gate
                - 'skip_gates': List of skip connection gates
        """
        B = ambient_stack.shape[0]
        device = ambient_stack.device
        
        # Process metadata
        flash_available, _ = self._process_metadata(
            flash_available, lights_on, B, device
        )
        
        # Apply flash_mask to zero out padded channels
        if flash_mask is not None:
            # Reshape mask: (B, 3*max_flash) or (3*max_flash,) -> (B, 3*max_flash, 1, 1) for broadcasting
            flash_mask = flash_mask.to(device)
            if flash_mask.dim() == 1:
                # Single sample: (3*max_flash,) -> (1, 3*max_flash, 1, 1)
                flash_mask = flash_mask.view(1, -1, 1, 1)
            elif flash_mask.dim() == 2:
                # Batched: (B, 3*max_flash) -> (B, 3*max_flash, 1, 1)
                flash_mask = flash_mask.view(B, -1, 1, 1)
            # Ensure batch dimension matches
            if flash_mask.shape[0] != B:
                flash_mask = flash_mask.expand(B, -1, -1, -1)
            # Multiply flash_stack by mask to zero out padded channels
            flash_stack = flash_stack * flash_mask
        
        # Detect if flash stack is all zeros (no flash available)
        if torch.all(flash_stack == 0):
            flash_available = torch.zeros(B, device=device)
        
        # ===== (A) Encode Ambient Stack =====
        ambient_bottleneck, ambient_skips, ambient_embedding = self.ambient_encoder(
            ambient_stack
        )
        
        # ===== (B) Encode Flash Stack =====
        flash_bottleneck, flash_skips, flash_embedding = self.flash_encoder(
            flash_stack
        )
        
        # ===== (C) Fuse Bottleneck Features =====
        fused_bottleneck, bottleneck_gate = self.fusion_bottleneck(
            ambient_bottleneck,
            flash_bottleneck,
            flash_available,
        )
        
        # ===== (D) Decode to Base Linear Image =====
        base_linear, skip_gates = self.decoder(
            fused_bottleneck,
            ambient_skips,
            flash_skips,
            flash_available,
        )
        
        # ===== (E) Apply HDRNet Tone Mapping =====
        final, a_map, b_map = self.tone_mapper(
            base_linear,
            ambient_embedding,
            flash_embedding,
            flash_available,
        )
        
        # Collect tone map info
        tone_map = {
            'a': a_map,
            'b': b_map,
            'bottleneck_gate': bottleneck_gate,
            'skip_gates': skip_gates,
        }
        
        return final, base_linear, tone_map
    
    def get_num_parameters(self) -> Dict[str, int]:
        """Get parameter counts for each module."""
        def count_params(module):
            return sum(p.numel() for p in module.parameters())
        
        return {
            'ambient_encoder': count_params(self.ambient_encoder),
            'flash_encoder': count_params(self.flash_encoder),
            'fusion_bottleneck': count_params(self.fusion_bottleneck),
            'skip_fusion': count_params(self.skip_fusion),
            'decoder': count_params(self.decoder),
            'tone_mapper': count_params(self.tone_mapper),
            'total': count_params(self),
        }


class FlambientFusionModelDynamic(nn.Module):
    """
    Dynamic version that handles variable number of input exposures.
    Uses attention-based aggregation for arbitrary exposure counts.
    """
    
    def __init__(
        self,
        max_ambient: int = 6,
        max_flash: int = 6,
        base_channels: int = 64,
        num_levels: int = 4,
        embedding_dim: int = 512,
        tone_grid: int = 16,
    ):
        super().__init__()
        
        from .encoders import DynamicEncoder
        
        self.max_ambient = max_ambient
        self.max_flash = max_flash
        
        # Dynamic encoders
        self.ambient_encoder = DynamicEncoder(
            max_exposures=max_ambient,
            base_channels=base_channels,
            num_levels=num_levels,
            embedding_dim=embedding_dim,
        )
        
        self.flash_encoder = DynamicEncoder(
            max_exposures=max_flash,
            base_channels=base_channels,
            num_levels=num_levels,
            embedding_dim=embedding_dim,
        )
        
        # Rest of architecture same as static version
        bottleneck_channels = self.ambient_encoder.bottleneck_channels
        skip_channels = self._get_skip_channels(base_channels, num_levels)
        
        self.fusion_bottleneck = FusionBottleneck(
            ambient_channels=bottleneck_channels,
            flash_channels=bottleneck_channels,
            out_channels=bottleneck_channels,
            use_cross_attention=True,
        )
        
        self.skip_fusion = MultiScaleSkipFusion(skip_channels)
        
        self.decoder = ResidualUNetDecoder(
            bottleneck_channels=bottleneck_channels,
            skip_channels=skip_channels,
            base_channels=base_channels,
            out_channels=3,
            use_bilinear=True,
        )
        
        self.tone_mapper = HDRNetToneMapper(
            embedding_dim=embedding_dim,
            hidden_dim=256,
            grid_size=tone_grid,
            num_channels=3,
        )
    
    def _get_skip_channels(self, base_channels: int, num_levels: int) -> List[int]:
        channels = []
        ch = base_channels
        for _ in range(num_levels):
            ch = min(ch * 2, 512)
            channels.append(ch)
        return channels
    
    def forward(
        self,
        ambient_stack: torch.Tensor,
        flash_stack: torch.Tensor,
        n_ambient: Optional[int] = None,
        n_flash: Optional[int] = None,
        flash_available: Optional[torch.Tensor] = None,
        lights_on: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass with dynamic exposure counts.
        
        Args:
            ambient_stack: (B, 3*N_ambient, H, W) or (B, N_ambient, 3, H, W)
            flash_stack: (B, 3*N_flash, H, W) or (B, N_flash, 3, H, W)
            n_ambient: Number of valid ambient exposures (optional)
            n_flash: Number of valid flash exposures (optional)
            flash_available: Optional flash availability mask
            lights_on: Optional lights on flag
        """
        B = ambient_stack.shape[0]
        device = ambient_stack.device
        
        if flash_available is None:
            flash_available = torch.ones(B, device=device)
        
        # Encode
        ambient_bottleneck, ambient_skips, ambient_embedding = self.ambient_encoder(
            ambient_stack, n_ambient
        )
        flash_bottleneck, flash_skips, flash_embedding = self.flash_encoder(
            flash_stack, n_flash
        )
        
        # Fuse
        fused_bottleneck, bottleneck_gate = self.fusion_bottleneck(
            ambient_bottleneck, flash_bottleneck, flash_available
        )
        
        # Decode
        base_linear, skip_gates = self.decoder(
            fused_bottleneck, ambient_skips, flash_skips, flash_available
        )
        
        # Tone map
        final, a_map, b_map = self.tone_mapper(
            base_linear, ambient_embedding, flash_embedding, flash_available
        )
        
        tone_map = {
            'a': a_map,
            'b': b_map,
            'bottleneck_gate': bottleneck_gate,
            'skip_gates': skip_gates,
        }
        
        return final, base_linear, tone_map


def create_model(
    config: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> FlambientFusionModel:
    """
    Factory function to create FlambientFusionModel from config.
    
    Args:
        config: Configuration dictionary
        **kwargs: Override config parameters
        
    Returns:
        Initialized FlambientFusionModel
    """
    default_config = {
        'n_ambient': 5,
        'n_flash': 3,
        'base_channels': 64,
        'num_levels': 4,
        'embedding_dim': 512,
        'tone_grid': 16,
        'use_residual_decoder': True,
        'use_multiscale_hdr': False,
        'use_cross_attention_fusion': True,
    }
    
    if config is not None:
        default_config.update(config)
    default_config.update(kwargs)
    
    return FlambientFusionModel(**default_config)

