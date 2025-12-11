"""
Shadow Loss for preserving detail in low-luminance regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class ShadowMaskGenerator(nn.Module):
    """
    Generates shadow region masks from input images.
    Shadow regions are low-luminance areas in ambient exposures.
    """
    
    def __init__(
        self,
        darkness_threshold: float = 0.2,
        blur_kernel_size: int = 5,
        use_soft_mask: bool = True,
    ):
        """
        Args:
            darkness_threshold: Threshold below which pixels are shadows (0-1)
            blur_kernel_size: Kernel size for smoothing
            use_soft_mask: Use soft gradual mask instead of binary
        """
        super().__init__()
        
        self.darkness_threshold = darkness_threshold
        self.blur_kernel_size = blur_kernel_size
        self.use_soft_mask = use_soft_mask
        
        # Gaussian blur kernel
        if blur_kernel_size > 0:
            sigma = blur_kernel_size / 4
            x = torch.arange(blur_kernel_size) - blur_kernel_size // 2
            kernel_1d = torch.exp(-x.float()**2 / (2 * sigma**2))
            kernel_2d = kernel_1d.unsqueeze(1) @ kernel_1d.unsqueeze(0)
            kernel_2d = kernel_2d / kernel_2d.sum()
            self.register_buffer('blur_kernel', kernel_2d.unsqueeze(0).unsqueeze(0))
        else:
            self.blur_kernel = None
    
    def forward(
        self,
        ambient_input: torch.Tensor,
        use_brightest: bool = True,
    ) -> torch.Tensor:
        """
        Generate shadow mask from ambient stack.
        
        Args:
            ambient_input: Ambient stack (B, 3*N, H, W)
            use_brightest: Use brightest exposure for shadow detection
            
        Returns:
            Shadow mask (B, 1, H, W) with values in [0, 1]
        """
        B, C, H, W = ambient_input.shape
        n_exposures = C // 3
        
        # Reshape to (B, N, 3, H, W)
        exposures = ambient_input.view(B, n_exposures, 3, H, W)
        
        # Convert to luminance
        lum_weights = torch.tensor(
            [0.2126, 0.7152, 0.0722],
            device=ambient_input.device,
            dtype=ambient_input.dtype
        ).view(1, 1, 3, 1, 1)
        
        luminance = (exposures * lum_weights).sum(dim=2)  # (B, N, H, W)
        
        if use_brightest:
            # Use brightest exposure for better shadow visibility
            mean_lum = luminance.mean(dim=(2, 3))
            brightest_idx = mean_lum.argmax(dim=1)
            
            selected_lum = torch.zeros(B, H, W, device=luminance.device)
            for b in range(B):
                selected_lum[b] = luminance[b, brightest_idx[b]]
        else:
            # Average across exposures
            selected_lum = luminance.mean(dim=1)
        
        # Normalize
        min_val = selected_lum.view(B, -1).min(dim=1, keepdim=True)[0].view(B, 1, 1)
        max_val = selected_lum.view(B, -1).max(dim=1, keepdim=True)[0].view(B, 1, 1)
        normalized = (selected_lum - min_val) / (max_val - min_val + 1e-8)
        
        if self.use_soft_mask:
            # Soft mask: higher weight for darker regions
            # Inverted and scaled luminance
            mask = 1.0 - normalized
            mask = torch.clamp(mask, 0, 1)
        else:
            # Binary mask
            mask = (normalized < self.darkness_threshold).float()
        
        mask = mask.unsqueeze(1)  # (B, 1, H, W)
        
        # Smooth
        if self.blur_kernel is not None:
            padding = self.blur_kernel_size // 2
            mask = F.conv2d(mask, self.blur_kernel, padding=padding)
            mask = torch.clamp(mask, 0, 1)
        
        return mask


class ShadowLoss(nn.Module):
    """
    Shadow-weighted reconstruction loss.
    Applies higher weight to dark/shadow regions to preserve detail.
    
    Shadow areas typically suffer from noise and loss of detail,
    so extra supervision helps maintain quality.
    """
    
    def __init__(
        self,
        weight: float = 2.0,
        darkness_threshold: float = 0.2,
        blur_kernel_size: int = 5,
        use_soft_mask: bool = True,
        base_weight: float = 1.0,
    ):
        """
        Args:
            weight: Extra weight for shadow regions
            darkness_threshold: Threshold for shadow detection
            blur_kernel_size: Kernel size for mask smoothing
            use_soft_mask: Use soft gradual weighting
            base_weight: Weight for non-shadow regions
        """
        super().__init__()
        
        self.weight = weight
        self.base_weight = base_weight
        
        self.mask_generator = ShadowMaskGenerator(
            darkness_threshold=darkness_threshold,
            blur_kernel_size=blur_kernel_size,
            use_soft_mask=use_soft_mask,
        )
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        ambient_input: torch.Tensor,
        precomputed_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute shadow-weighted loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            ambient_input: Ambient stack for mask generation (B, 3*N, H, W)
            precomputed_mask: Optional precomputed shadow mask
            
        Returns:
            loss: Scalar shadow-weighted loss
            mask: Generated shadow mask for visualization
        """
        # Generate or use precomputed mask
        if precomputed_mask is not None:
            mask = precomputed_mask
        else:
            mask = self.mask_generator(ambient_input)
        
        # Compute pixelwise L1 loss
        l1_map = torch.abs(pred - target)
        
        # Weight: higher in shadows
        weight_map = self.base_weight + mask * (self.weight - self.base_weight)
        
        # Weighted mean
        weighted_loss = (l1_map * weight_map).mean()
        
        return weighted_loss, mask


class ShadowPerceptualLoss(nn.Module):
    """
    Perceptual loss focused on shadow regions.
    Uses VGG features weighted by shadow mask.
    """
    
    def __init__(
        self,
        weight: float = 1.0,
        darkness_threshold: float = 0.2,
    ):
        super().__init__()
        
        self.weight = weight
        
        self.mask_generator = ShadowMaskGenerator(
            darkness_threshold=darkness_threshold,
            use_soft_mask=True,
        )
        
        # Import VGG features
        from .perceptual import VGG16Features
        self.vgg = VGG16Features(layers=['relu2_2', 'relu3_3'])
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        ambient_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute shadow-weighted perceptual loss."""
        
        # Generate shadow mask
        mask = self.mask_generator(ambient_input)
        
        # Clamp inputs
        pred_clamped = torch.clamp(pred, 0, 1)
        target_clamped = torch.clamp(target, 0, 1)
        
        # Extract VGG features
        pred_features = self.vgg(pred_clamped)
        target_features = self.vgg(target_clamped)
        
        # Compute weighted loss at each layer
        total_loss = 0.0
        for pred_f, target_f in zip(pred_features, target_features):
            # Downsample mask to feature resolution
            mask_resized = F.interpolate(
                mask,
                size=pred_f.shape[2:],
                mode='bilinear',
                align_corners=False
            )
            
            # L1 at feature level
            diff = torch.abs(pred_f - target_f)
            
            # Weight by shadow mask
            weighted_diff = diff * (1 + mask_resized * (self.weight - 1))
            total_loss = total_loss + weighted_diff.mean()
        
        return total_loss, mask

