"""
Window-weighted Loss for preserving window detail.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class WindowMaskGenerator(nn.Module):
    """
    Generates window region masks from input images.
    Windows are typically bright regions in dark ambient exposures.
    """
    
    def __init__(
        self,
        brightness_threshold: float = 0.7,
        min_area_ratio: float = 0.001,
        blur_kernel_size: int = 5,
    ):
        """
        Args:
            brightness_threshold: Threshold for identifying bright pixels (0-1)
            min_area_ratio: Minimum ratio of bright area to be considered a window
            blur_kernel_size: Kernel size for smoothing the mask
        """
        super().__init__()
        
        self.brightness_threshold = brightness_threshold
        self.min_area_ratio = min_area_ratio
        self.blur_kernel_size = blur_kernel_size
        
        # Create Gaussian blur kernel
        if blur_kernel_size > 0:
            sigma = blur_kernel_size / 4
            x = torch.arange(blur_kernel_size) - blur_kernel_size // 2
            kernel_1d = torch.exp(-x**2 / (2 * sigma**2))
            kernel_2d = kernel_1d.unsqueeze(1) @ kernel_1d.unsqueeze(0)
            kernel_2d = kernel_2d / kernel_2d.sum()
            self.register_buffer('blur_kernel', kernel_2d.unsqueeze(0).unsqueeze(0))
        else:
            self.blur_kernel = None
    
    def forward(
        self,
        ambient_input: torch.Tensor,
        use_darkest: bool = True,
    ) -> torch.Tensor:
        """
        Generate window mask from ambient stack.
        
        Args:
            ambient_input: Ambient stack (B, 3*N, H, W)
            use_darkest: Use darkest exposure for better window contrast
            
        Returns:
            Window mask (B, 1, H, W) with values in [0, 1]
        """
        B, C, H, W = ambient_input.shape
        n_exposures = C // 3
        
        # Reshape to (B, N, 3, H, W)
        exposures = ambient_input.view(B, n_exposures, 3, H, W)
        
        # Convert to luminance
        luminance_weights = torch.tensor(
            [0.2126, 0.7152, 0.0722],
            device=ambient_input.device,
            dtype=ambient_input.dtype
        ).view(1, 1, 3, 1, 1)
        
        luminance = (exposures * luminance_weights).sum(dim=2)  # (B, N, H, W)
        
        if use_darkest:
            # Use the darkest exposure (best window contrast)
            mean_luminance = luminance.mean(dim=(2, 3))  # (B, N)
            darkest_idx = mean_luminance.argmin(dim=1)  # (B,)
            
            # Gather darkest exposure
            selected_lum = torch.zeros(B, H, W, device=luminance.device)
            for b in range(B):
                selected_lum[b] = luminance[b, darkest_idx[b]]
        else:
            # Average across exposures
            selected_lum = luminance.mean(dim=1)  # (B, H, W)
        
        # Normalize to [0, 1]
        min_val = selected_lum.view(B, -1).min(dim=1, keepdim=True)[0].view(B, 1, 1)
        max_val = selected_lum.view(B, -1).max(dim=1, keepdim=True)[0].view(B, 1, 1)
        normalized = (selected_lum - min_val) / (max_val - min_val + 1e-8)
        
        # Threshold to create binary mask
        mask = (normalized > self.brightness_threshold).float()
        
        # Add channel dimension
        mask = mask.unsqueeze(1)  # (B, 1, H, W)
        
        # Smooth the mask
        if self.blur_kernel is not None:
            # Apply Gaussian blur
            padding = self.blur_kernel_size // 2
            mask = F.conv2d(mask, self.blur_kernel, padding=padding)
            mask = torch.clamp(mask, 0, 1)
        
        # Filter out small regions (noise)
        total_pixels = H * W
        mask_area = mask.view(B, -1).sum(dim=1, keepdim=True)  # (B, 1)
        area_ratio = mask_area / total_pixels
        
        # Zero out masks that are too small
        valid_mask = (area_ratio > self.min_area_ratio).float().view(B, 1, 1, 1)
        mask = mask * valid_mask
        
        return mask


class WindowWeightedLoss(nn.Module):
    """
    Window-weighted reconstruction loss.
    Applies higher weight to window regions to preserve detail.
    
    L_window = λ * L1(pred[mask], target[mask])
    """
    
    def __init__(
        self,
        weight: float = 2.0,
        brightness_threshold: float = 0.7,
        base_loss_weight: float = 1.0,
        blur_kernel_size: int = 5,
    ):
        """
        Args:
            weight: Extra weight for window regions
            brightness_threshold: Threshold for window detection
            base_loss_weight: Weight for non-window regions
            blur_kernel_size: Kernel size for mask smoothing
        """
        super().__init__()
        
        self.weight = weight
        self.base_loss_weight = base_loss_weight
        
        self.mask_generator = WindowMaskGenerator(
            brightness_threshold=brightness_threshold,
            blur_kernel_size=blur_kernel_size,
        )
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        ambient_input: torch.Tensor,
        precomputed_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute window-weighted loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            ambient_input: Ambient stack for mask generation (B, 3*N, H, W)
            precomputed_mask: Optional precomputed window mask
            
        Returns:
            loss: Scalar window-weighted loss
            mask: Generated window mask for visualization
        """
        # Generate or use precomputed mask
        if precomputed_mask is not None:
            mask = precomputed_mask
        else:
            mask = self.mask_generator(ambient_input)
        
        # Compute pixelwise L1 loss
        l1_map = torch.abs(pred - target)
        
        # Weight by mask
        # Higher weight inside windows, normal weight outside
        weight_map = self.base_loss_weight + mask * (self.weight - self.base_loss_weight)
        
        # Weighted mean
        weighted_loss = (l1_map * weight_map).mean()
        
        return weighted_loss, mask


class AdaptiveWindowLoss(nn.Module):
    """
    Adaptive window loss that adjusts threshold based on image statistics.
    """
    
    def __init__(
        self,
        base_weight: float = 2.0,
        percentile_threshold: float = 0.95,
        blur_kernel_size: int = 5,
    ):
        """
        Args:
            base_weight: Base weight for window regions
            percentile_threshold: Use top percentile as threshold
            blur_kernel_size: Kernel size for mask smoothing
        """
        super().__init__()
        
        self.base_weight = base_weight
        self.percentile_threshold = percentile_threshold
        self.blur_kernel_size = blur_kernel_size
        
        # Blur kernel
        if blur_kernel_size > 0:
            sigma = blur_kernel_size / 4
            x = torch.arange(blur_kernel_size) - blur_kernel_size // 2
            kernel_1d = torch.exp(-x.float()**2 / (2 * sigma**2))
            kernel_2d = kernel_1d.unsqueeze(1) @ kernel_1d.unsqueeze(0)
            kernel_2d = kernel_2d / kernel_2d.sum()
            self.register_buffer('blur_kernel', kernel_2d.unsqueeze(0).unsqueeze(0))
    
    def _compute_adaptive_mask(
        self,
        ambient_input: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mask with adaptive threshold."""
        B, C, H, W = ambient_input.shape
        n_exposures = C // 3
        
        # Reshape and compute luminance
        exposures = ambient_input.view(B, n_exposures, 3, H, W)
        lum_weights = torch.tensor(
            [0.2126, 0.7152, 0.0722],
            device=ambient_input.device,
            dtype=ambient_input.dtype
        ).view(1, 1, 3, 1, 1)
        
        luminance = (exposures * lum_weights).sum(dim=2)
        
        # Use darkest exposure
        mean_lum = luminance.mean(dim=(2, 3))
        darkest_idx = mean_lum.argmin(dim=1)
        
        selected = torch.zeros(B, H, W, device=luminance.device)
        for b in range(B):
            selected[b] = luminance[b, darkest_idx[b]]
        
        # Adaptive threshold per image
        masks = []
        for b in range(B):
            flat = selected[b].flatten()
            threshold = torch.quantile(flat, self.percentile_threshold)
            mask = (selected[b:b+1] > threshold).float()  # (1, H, W)
            masks.append(mask)
        
        mask = torch.stack(masks, dim=0)  # (B, 1, H, W) - already has channel dim from selected[b:b+1]
        
        # Smooth
        if hasattr(self, 'blur_kernel') and self.blur_kernel is not None:
            padding = self.blur_kernel_size // 2
            mask = F.conv2d(mask, self.blur_kernel, padding=padding)
            mask = torch.clamp(mask, 0, 1)
        
        return mask
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        ambient_input: torch.Tensor,
        precomputed_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute adaptive window-weighted loss."""
        if precomputed_mask is not None:
            mask = precomputed_mask
        else:
            mask = self._compute_adaptive_mask(ambient_input)
        
        l1_map = torch.abs(pred - target)
        weight_map = 1.0 + mask * (self.base_weight - 1.0)
        
        weighted_loss = (l1_map * weight_map).mean()
        
        return weighted_loss, mask

