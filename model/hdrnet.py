"""
HDRNet-style Global Tone Mapping Head.
Produces per-region affine transforms for tone mapping.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class AffineGridPredictor(nn.Module):
    """
    MLP that predicts affine transform coefficients (a, b) on a coarse grid.
    
    final = a(x) * base + b(x)
    """
    
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 256,
        grid_size: int = 16,
        num_channels: int = 3,
    ):
        """
        Args:
            embedding_dim: Input embedding dimension
            hidden_dim: Hidden layer dimension
            grid_size: Size of the output affine grid (grid_size x grid_size)
            num_channels: Number of output channels (3 for RGB)
        """
        super().__init__()
        
        self.grid_size = grid_size
        self.num_channels = num_channels
        
        # Output: per-channel a and b -> 2 * num_channels * grid_size * grid_size
        output_dim = 2 * num_channels * grid_size * grid_size
        
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        
        # Initialize to identity transform (a=1, b=0)
        self._init_identity()
    
    def _init_identity(self):
        """Initialize MLP to produce identity transform."""
        # Set final layer bias to produce a=1, b=0
        with torch.no_grad():
            final_layer = self.mlp[-1]
            final_layer.weight.zero_()
            
            # Split bias into a and b portions
            half = final_layer.bias.shape[0] // 2
            final_layer.bias[:half].fill_(1.0)  # a = 1
            final_layer.bias[half:].zero_()      # b = 0
    
    def forward(self, embedding: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict affine transform grids.
        
        Args:
            embedding: Global embedding (B, embedding_dim)
            
        Returns:
            a: Scale grid (B, num_channels, grid_size, grid_size)
            b: Offset grid (B, num_channels, grid_size, grid_size)
        """
        B = embedding.shape[0]
        
        # Predict flattened coefficients
        coeffs = self.mlp(embedding)
        
        # Reshape to (B, 2, C, H, W)
        coeffs = coeffs.view(
            B, 2, self.num_channels, self.grid_size, self.grid_size
        )
        
        a = coeffs[:, 0]  # (B, C, H, W)
        b = coeffs[:, 1]  # (B, C, H, W)
        
        return a, b


class BilateralSlice(nn.Module):
    """
    Bilateral slicing for applying coarse grid to full resolution.
    Uses trilinear interpolation in (x, y, luminance) space.
    """
    
    def __init__(self, use_luminance_guide: bool = True):
        super().__init__()
        self.use_luminance_guide = use_luminance_guide
    
    def forward(
        self,
        coeffs: torch.Tensor,
        guide: torch.Tensor,
        full_res: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply bilateral slicing.
        
        Args:
            coeffs: Affine coefficients (B, C, grid_h, grid_w) or (B, C, luma_bins, grid_h, grid_w)
            guide: Guide image for slicing (B, 1, H, W) - usually luminance
            full_res: Full resolution image for spatial coordinates (B, C, H, W)
            
        Returns:
            Sliced coefficients at full resolution (B, C, H, W)
        """
        if not self.use_luminance_guide or coeffs.dim() == 4:
            # Simple bilinear upsampling
            return F.interpolate(
                coeffs,
                size=full_res.shape[2:],
                mode='bilinear',
                align_corners=False,
            )
        
        # Bilateral slicing with luminance guide
        B, C, L, gh, gw = coeffs.shape
        _, _, H, W = full_res.shape
        
        # Normalize guide to [0, 1]
        guide_norm = (guide - guide.min()) / (guide.max() - guide.min() + 1e-8)
        
        # Create sampling grid
        # Spatial: [-1, 1] grid
        y = torch.linspace(-1, 1, H, device=coeffs.device)
        x = torch.linspace(-1, 1, W, device=coeffs.device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        
        # Luminance: map guide to [-1, 1]
        grid_l = 2 * guide_norm - 1  # (B, 1, H, W)
        
        # Stack into sampling grid (B, H, W, 3)
        spatial_grid = torch.stack([grid_x, grid_y], dim=-1)
        spatial_grid = spatial_grid.unsqueeze(0).expand(B, -1, -1, -1)
        
        # Slice per channel
        sliced = []
        for c in range(C):
            coeff_c = coeffs[:, c:c+1]  # (B, 1, L, gh, gw)
            
            # 3D grid sample
            grid_3d = torch.cat([
                spatial_grid,
                grid_l.permute(0, 2, 3, 1)  # (B, H, W, 1)
            ], dim=-1)
            
            sliced_c = F.grid_sample(
                coeff_c,
                grid_3d.unsqueeze(1),  # (B, 1, H, W, 3)
                mode='bilinear',
                padding_mode='border',
                align_corners=False,
            )
            sliced.append(sliced_c.squeeze(2))  # (B, 1, H, W)
        
        return torch.cat(sliced, dim=1)  # (B, C, H, W)


class HDRNetToneMapper(nn.Module):
    """
    HDRNet-style global tone mapping head.
    
    Combines global ambient + flash embeddings,
    predicts per-region affine transforms,
    and applies: final = a(x) * base + b(x)
    
    This module performs:
    - Global exposure correction
    - White balance stabilization
    - Mixed-light correction
    - Studio-style tone mapping
    """
    
    def __init__(
        self,
        embedding_dim: int = 512,
        hidden_dim: int = 256,
        grid_size: int = 16,
        num_channels: int = 3,
        use_bilateral: bool = False,
    ):
        """
        Args:
            embedding_dim: Input embedding dimension (per encoder)
            hidden_dim: MLP hidden dimension
            grid_size: Tone grid resolution (16x16 or 32x32)
            num_channels: Number of color channels (3 for RGB)
            use_bilateral: Use bilateral slicing (vs simple bilinear upsample)
        """
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.grid_size = grid_size
        self.num_channels = num_channels
        self.use_bilateral = use_bilateral
        
        # Combine ambient + flash embeddings
        self.embedding_fusion = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
        )
        
        # Predict affine grid
        self.affine_predictor = AffineGridPredictor(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            grid_size=grid_size,
            num_channels=num_channels,
        )
        
        # Bilateral slicing (optional)
        self.slicer = BilateralSlice(use_luminance_guide=use_bilateral)
        
        # Optional: local refinement network
        self.local_refine = nn.Sequential(
            nn.Conv2d(num_channels * 3, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, num_channels * 2, kernel_size=3, padding=1),
        )
        self.use_local_refine = True
    
    def forward(
        self,
        base_image: torch.Tensor,
        ambient_embedding: torch.Tensor,
        flash_embedding: torch.Tensor,
        flash_available: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply HDRNet tone mapping.
        
        Args:
            base_image: Base linear RGB output from decoder (B, 3, H, W)
            ambient_embedding: Global ambient embedding (B, D)
            flash_embedding: Global flash embedding (B, D)
            flash_available: Optional mask (B,) for samples with flash
            
        Returns:
            final_image: Tone-mapped output (B, 3, H, W)
            a_map: Applied scale map (B, 3, H, W)
            b_map: Applied offset map (B, 3, H, W)
        """
        B, C, H, W = base_image.shape
        
        # Zero out flash embedding if not available
        if flash_available is not None:
            mask = flash_available.view(-1, 1).float()
            flash_embedding = flash_embedding * mask
        
        # Fuse embeddings
        combined = torch.cat([ambient_embedding, flash_embedding], dim=1)
        fused_embedding = self.embedding_fusion(combined)
        
        # Predict affine grids
        a_grid, b_grid = self.affine_predictor(fused_embedding)
        
        # Upsample to full resolution
        if self.use_bilateral:
            # Use luminance as guide
            luminance = 0.2126 * base_image[:, 0:1] + \
                       0.7152 * base_image[:, 1:2] + \
                       0.0722 * base_image[:, 2:3]
            a_map = self.slicer(a_grid, luminance, base_image)
            b_map = self.slicer(b_grid, luminance, base_image)
        else:
            # Simple bilinear upsampling
            a_map = F.interpolate(
                a_grid, size=(H, W),
                mode='bilinear', align_corners=False
            )
            b_map = F.interpolate(
                b_grid, size=(H, W),
                mode='bilinear', align_corners=False
            )
        
        # Optional local refinement
        if self.use_local_refine:
            # Concatenate base image with coarse tone maps
            refine_input = torch.cat([base_image, a_map, b_map], dim=1)
            local_adjustments = self.local_refine(refine_input)
            
            # Split into local a and b adjustments
            local_a = local_adjustments[:, :C]
            local_b = local_adjustments[:, C:]
            
            # Add local refinements (small adjustments)
            a_map = a_map + 0.1 * local_a
            b_map = b_map + 0.1 * local_b
        
        # Apply affine transform
        final_image = a_map * base_image + b_map
        
        # Clamp to valid range (0-1 for normalized, or just ensure non-negative)
        final_image = torch.clamp(final_image, min=0.0)
        
        return final_image, a_map, b_map


class MultiScaleHDRNet(nn.Module):
    """
    Multi-scale HDRNet for better local adaptation.
    Predicts affine transforms at multiple resolutions and combines them.
    """
    
    def __init__(
        self,
        embedding_dim: int = 512,
        hidden_dim: int = 256,
        grid_sizes: Tuple[int, ...] = (8, 16, 32),
        num_channels: int = 3,
    ):
        super().__init__()
        
        self.grid_sizes = grid_sizes
        self.num_scales = len(grid_sizes)
        
        # Embedding fusion
        self.embedding_fusion = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
        )
        
        # Multi-scale predictors
        self.predictors = nn.ModuleList([
            AffineGridPredictor(
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                grid_size=gs,
                num_channels=num_channels,
            )
            for gs in grid_sizes
        ])
        
        # Scale weights (learned)
        self.scale_weights = nn.Parameter(torch.ones(self.num_scales) / self.num_scales)
    
    def forward(
        self,
        base_image: torch.Tensor,
        ambient_embedding: torch.Tensor,
        flash_embedding: torch.Tensor,
        flash_available: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply multi-scale tone mapping."""
        
        B, C, H, W = base_image.shape
        
        # Zero out flash embedding if not available
        if flash_available is not None:
            mask = flash_available.view(-1, 1).float()
            flash_embedding = flash_embedding * mask
        
        # Fuse embeddings
        combined = torch.cat([ambient_embedding, flash_embedding], dim=1)
        fused_embedding = self.embedding_fusion(combined)
        
        # Predict at each scale
        a_maps = []
        b_maps = []
        
        weights = F.softmax(self.scale_weights, dim=0)
        
        for predictor, weight in zip(self.predictors, weights):
            a_grid, b_grid = predictor(fused_embedding)
            
            # Upsample to full resolution
            a_full = F.interpolate(
                a_grid, size=(H, W),
                mode='bilinear', align_corners=False
            )
            b_full = F.interpolate(
                b_grid, size=(H, W),
                mode='bilinear', align_corners=False
            )
            
            a_maps.append(weight * a_full)
            b_maps.append(weight * b_full)
        
        # Combine scales
        a_map = sum(a_maps)
        b_map = sum(b_maps)
        
        # Apply affine transform
        final_image = a_map * base_image + b_map
        final_image = torch.clamp(final_image, min=0.0)
        
        return final_image, a_map, b_map

