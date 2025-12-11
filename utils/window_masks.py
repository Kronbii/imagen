"""
Window mask extraction utilities.
Windows are bright regions in dark ambient exposures.
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple


def extract_window_mask(
    dark_ambient: torch.Tensor,
    brightness_threshold: float = 0.6,
    blur_kernel_size: int = 5,
    min_area_ratio: float = 0.001,
) -> torch.Tensor:
    """
    Extract window mask from dark ambient exposure.
    
    Windows are typically bright regions in dark ambient exposures.
    Uses luminance thresholding + morphological operations.
    
    Args:
        dark_ambient: Dark ambient exposure (B, 3, H, W) or (3, H, W)
        brightness_threshold: Threshold for identifying bright pixels (0-1)
        blur_kernel_size: Kernel size for Gaussian blur smoothing
        min_area_ratio: Minimum ratio of bright area to be considered valid
        
    Returns:
        Window mask (B, 1, H, W) or (1, H, W) with values in [0, 1]
    """
    # Handle single image vs batch
    if dark_ambient.dim() == 3:
        dark_ambient = dark_ambient.unsqueeze(0)
        squeeze_output = True
    else:
        squeeze_output = False
    
    B, C, H, W = dark_ambient.shape
    
    # Convert to luminance
    # Weights: R=0.2126, G=0.7152, B=0.0722
    if C == 3:
        weights = torch.tensor(
            [0.2126, 0.7152, 0.0722],
            device=dark_ambient.device,
            dtype=dark_ambient.dtype
        ).view(1, 3, 1, 1)
        luminance = (dark_ambient * weights).sum(dim=1, keepdim=True)  # (B, 1, H, W)
    else:
        # Already grayscale
        luminance = dark_ambient[:, 0:1] if C > 1 else dark_ambient
    
    # Normalize to [0, 1] per image
    luminance_flat = luminance.view(B, -1)
    min_vals = luminance_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
    max_vals = luminance_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
    luminance_norm = (luminance - min_vals) / (max_vals - min_vals + 1e-8)
    
    # Threshold to create binary mask
    mask = (luminance_norm > brightness_threshold).float()
    
    # Apply Gaussian blur for smoothing
    if blur_kernel_size > 0:
        # Create Gaussian kernel
        sigma = blur_kernel_size / 4.0
        kernel_1d = torch.arange(
            blur_kernel_size, dtype=torch.float32, device=dark_ambient.device
        ) - blur_kernel_size // 2
        kernel_1d = torch.exp(-kernel_1d ** 2 / (2 * sigma ** 2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d.unsqueeze(1) @ kernel_1d.unsqueeze(0)
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, K, K)
        
        # Apply convolution
        padding = blur_kernel_size // 2
        mask = F.conv2d(mask, kernel_2d, padding=padding, groups=1)
        mask = torch.clamp(mask, 0, 1)
    
    # Morphological operations (dilation then erosion)
    # Dilation (close operation)
    kernel_5x5 = torch.ones(1, 1, 5, 5, device=dark_ambient.device) / 25.0
    mask = F.conv2d(mask, kernel_5x5, padding=2)
    mask = (mask > 0.5).float()
    
    # Erosion (open operation)
    kernel_3x3 = torch.ones(1, 1, 3, 3, device=dark_ambient.device) / 9.0
    mask = F.conv2d(mask, kernel_3x3, padding=1)
    mask = (mask > 0.5).float()
    
    # Filter out small regions
    total_pixels = H * W
    mask_area = mask.view(B, -1).sum(dim=1, keepdim=True)  # (B, 1)
    area_ratio = mask_area / total_pixels
    
    # Zero out masks that are too small
    valid_mask = (area_ratio > min_area_ratio).float().view(B, 1, 1, 1)
    mask = mask * valid_mask
    
    if squeeze_output:
        mask = mask.squeeze(0)
    
    return mask


def extract_window_mask_batch(
    ambient_stack: torch.Tensor,
    n_ambient: int,
    brightness_threshold: float = 0.6,
) -> torch.Tensor:
    """
    Extract window mask from ambient stack by selecting darkest exposure.
    
    Args:
        ambient_stack: Ambient stack (B, 3*N, H, W)
        n_ambient: Number of ambient exposures
        brightness_threshold: Threshold for window detection
        
    Returns:
        Window mask (B, 1, H, W)
    """
    B, C, H, W = ambient_stack.shape
    n_exposures = C // 3
    
    # Reshape to (B, N, 3, H, W)
    exposures = ambient_stack.view(B, n_exposures, 3, H, W)
    
    # Compute mean luminance per exposure
    lum_weights = torch.tensor(
        [0.2126, 0.7152, 0.0722],
        device=ambient_stack.device,
        dtype=ambient_stack.dtype
    ).view(1, 1, 3, 1, 1)
    
    luminance = (exposures * lum_weights).sum(dim=2)  # (B, N, H, W)
    mean_lum = luminance.mean(dim=(2, 3))  # (B, N)
    
    # Select darkest exposure (best window contrast)
    darkest_idx = mean_lum.argmin(dim=1)  # (B,)
    
    # Extract darkest exposure
    darkest = torch.zeros(B, 3, H, W, device=ambient_stack.device)
    for b in range(B):
        darkest[b] = exposures[b, darkest_idx[b]]
    
    # Extract window mask
    return extract_window_mask(
        darkest,
        brightness_threshold=brightness_threshold,
    )

