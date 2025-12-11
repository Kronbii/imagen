"""
Shadow mask extraction utilities.
Shadows are low-luminance regions in bright ambient exposures.
"""

import torch
import torch.nn.functional as F
from typing import Optional


def extract_shadow_mask(
    bright_ambient: torch.Tensor,
    darkness_threshold: float = 0.15,
    blur_kernel_size: int = 5,
) -> torch.Tensor:
    """
    Extract shadow mask from bright ambient exposure.
    
    Shadows are low-luminance regions in bright ambient exposures.
    Uses luminance thresholding + morphological operations.
    
    Args:
        bright_ambient: Bright ambient exposure (B, 3, H, W) or (3, H, W)
        darkness_threshold: Threshold below which pixels are shadows (0-1)
        blur_kernel_size: Kernel size for Gaussian blur smoothing
        
    Returns:
        Shadow mask (B, 1, H, W) or (1, H, W) with values in [0, 1]
    """
    # Handle single image vs batch
    if bright_ambient.dim() == 3:
        bright_ambient = bright_ambient.unsqueeze(0)
        squeeze_output = True
    else:
        squeeze_output = False
    
    B, C, H, W = bright_ambient.shape
    
    # Convert to luminance
    if C == 3:
        weights = torch.tensor(
            [0.2126, 0.7152, 0.0722],
            device=bright_ambient.device,
            dtype=bright_ambient.dtype
        ).view(1, 3, 1, 1)
        luminance = (bright_ambient * weights).sum(dim=1, keepdim=True)  # (B, 1, H, W)
    else:
        luminance = bright_ambient[:, 0:1] if C > 1 else bright_ambient
    
    # Normalize to [0, 1] per image
    luminance_flat = luminance.view(B, -1)
    min_vals = luminance_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
    max_vals = luminance_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
    luminance_norm = (luminance - min_vals) / (max_vals - min_vals + 1e-8)
    
    # Threshold: shadows are dark regions
    mask = (luminance_norm < darkness_threshold).float()
    
    # Apply Gaussian blur for smoothing
    if blur_kernel_size > 0:
        sigma = blur_kernel_size / 4.0
        kernel_1d = torch.arange(
            blur_kernel_size, dtype=torch.float32, device=bright_ambient.device
        ) - blur_kernel_size // 2
        kernel_1d = torch.exp(-kernel_1d ** 2 / (2 * sigma ** 2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d.unsqueeze(1) @ kernel_1d.unsqueeze(0)
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)
        
        padding = blur_kernel_size // 2
        mask = F.conv2d(mask, kernel_2d, padding=padding, groups=1)
        mask = torch.clamp(mask, 0, 1)
    
    # Morphological operations: close(5x5) then open(3x3)
    # Close: dilation then erosion (fills small holes)
    kernel_5x5 = torch.ones(1, 1, 5, 5, device=bright_ambient.device) / 25.0
    mask = F.conv2d(mask, kernel_5x5, padding=2)
    mask = (mask > 0.5).float()
    
    # Open: erosion then dilation (removes small noise)
    kernel_3x3 = torch.ones(1, 1, 3, 3, device=bright_ambient.device) / 9.0
    mask = F.conv2d(mask, kernel_3x3, padding=1)
    mask = (mask > 0.5).float()
    
    if squeeze_output:
        mask = mask.squeeze(0)
    
    return mask


def extract_shadow_mask_batch(
    ambient_stack: torch.Tensor,
    n_ambient: int,
    darkness_threshold: float = 0.15,
) -> torch.Tensor:
    """
    Extract shadow mask from ambient stack by selecting brightest exposure.
    
    Args:
        ambient_stack: Ambient stack (B, 3*N, H, W)
        n_ambient: Number of ambient exposures
        darkness_threshold: Threshold for shadow detection
        
    Returns:
        Shadow mask (B, 1, H, W)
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
    
    # Select brightest exposure (best shadow visibility)
    brightest_idx = mean_lum.argmax(dim=1)  # (B,)
    
    # Extract brightest exposure
    brightest = torch.zeros(B, 3, H, W, device=ambient_stack.device)
    for b in range(B):
        brightest[b] = exposures[b, brightest_idx[b]]
    
    # Extract shadow mask
    return extract_shadow_mask(
        brightest,
        darkness_threshold=darkness_threshold,
    )

