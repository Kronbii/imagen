"""
Debug visualization utilities for training monitoring.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def overlay_window_mask(
    image: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 0.5,
    color: Tuple[float, float, float] = (1.0, 1.0, 0.0),  # Yellow
) -> torch.Tensor:
    """
    Overlay window mask on image for visualization.
    
    Args:
        image: Image tensor (B, 3, H, W) or (3, H, W)
        mask: Window mask (B, 1, H, W) or (1, H, W)
        alpha: Overlay transparency
        color: RGB color for overlay (0-1 range)
        
    Returns:
        Overlaid image with same shape as input
    """
    # Handle dimensions
    if image.dim() == 3:
        image = image.unsqueeze(0)
        mask = mask.unsqueeze(0) if mask.dim() == 3 else mask
        squeeze = True
    else:
        squeeze = False
    
    B, C, H, W = image.shape
    
    # Ensure mask has channel dimension
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    
    # Expand mask to RGB
    mask_rgb = mask.expand(B, 3, H, W)
    
    # Create color overlay
    color_tensor = torch.tensor(
        color, device=image.device, dtype=image.dtype
    ).view(1, 3, 1, 1)
    
    # Blend: image * (1 - alpha*mask) + color * alpha*mask
    overlay = image * (1 - alpha * mask_rgb) + color_tensor * alpha * mask_rgb
    
    if squeeze:
        overlay = overlay.squeeze(0)
    
    return overlay


def overlay_shadow_mask(
    image: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 0.5,
    color: Tuple[float, float, float] = (0.0, 0.0, 1.0),  # Blue
) -> torch.Tensor:
    """
    Overlay shadow mask on image for visualization.
    
    Args:
        image: Image tensor (B, 3, H, W) or (3, H, W)
        mask: Shadow mask (B, 1, H, W) or (1, H, W)
        alpha: Overlay transparency
        color: RGB color for overlay (0-1 range)
        
    Returns:
        Overlaid image with same shape as input
    """
    # Handle dimensions
    if image.dim() == 3:
        image = image.unsqueeze(0)
        mask = mask.unsqueeze(0) if mask.dim() == 3 else mask
        squeeze = True
    else:
        squeeze = False
    
    B, C, H, W = image.shape
    
    # Ensure mask has channel dimension
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    
    # Expand mask to RGB
    mask_rgb = mask.expand(B, 3, H, W)
    
    # Create color overlay
    color_tensor = torch.tensor(
        color, device=image.device, dtype=image.dtype
    ).view(1, 3, 1, 1)
    
    # Blend
    overlay = image * (1 - alpha * mask_rgb) + color_tensor * alpha * mask_rgb
    
    if squeeze:
        overlay = overlay.squeeze(0)
    
    return overlay


def tensor_to_numpy(image: torch.Tensor) -> np.ndarray:
    """Convert torch tensor to numpy array for saving."""
    if image.dim() == 4:
        image = image[0]  # Take first in batch
    
    # Clamp and convert
    image = torch.clamp(image, 0, 1)
    
    # (C, H, W) -> (H, W, C)
    if image.dim() == 3:
        image = image.permute(1, 2, 0)
    
    # Convert to uint8
    image_np = (image.cpu().numpy() * 255).astype(np.uint8)
    
    return image_np


def save_image(
    image: torch.Tensor,
    path: str,
    normalize: bool = True,
):
    """Save image tensor to file."""
    image_np = tensor_to_numpy(image)
    
    if HAS_PIL:
        pil_img = Image.fromarray(image_np)
        pil_img.save(path)
    elif HAS_CV2:
        # OpenCV uses BGR
        if image_np.shape[2] == 3:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, image_np)
    else:
        raise ImportError("PIL or cv2 required for saving images")


def save_debug_visuals(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_mask: Optional[torch.Tensor] = None,
    shadow_mask: Optional[torch.Tensor] = None,
    save_dir: str = "./logs/debug",
    prefix: str = "debug",
    epoch: int = 0,
    step: int = 0,
):
    """
    Save debug visualizations including overlays.
    
    Args:
        pred: Predicted image (B, 3, H, W)
        target: Target image (B, 3, H, W)
        window_mask: Optional window mask (B, 1, H, W)
        shadow_mask: Optional shadow mask (B, 1, H, W)
        save_dir: Directory to save images
        prefix: Filename prefix
        epoch: Current epoch
        step: Current step
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Save base images
    save_image(pred, str(save_path / f"{prefix}_pred_epoch{epoch}_step{step}.png"))
    save_image(target, str(save_path / f"{prefix}_target_epoch{epoch}_step{step}.png"))
    
    # Save overlays if masks provided
    if window_mask is not None:
        window_overlay = overlay_window_mask(pred, window_mask)
        save_image(
            window_overlay,
            str(save_path / f"{prefix}_window_overlay_epoch{epoch}_step{step}.png")
        )
    
    if shadow_mask is not None:
        shadow_overlay = overlay_shadow_mask(pred, shadow_mask)
        save_image(
            shadow_overlay,
            str(save_path / f"{prefix}_shadow_overlay_epoch{epoch}_step{step}.png")
        )
    
    # Save combined overlay if both masks available
    if window_mask is not None and shadow_mask is not None:
        # Combine masks
        combined = overlay_window_mask(pred, window_mask, alpha=0.3)
        combined = overlay_shadow_mask(combined, shadow_mask, alpha=0.3)
        save_image(
            combined,
            str(save_path / f"{prefix}_combined_overlay_epoch{epoch}_step{step}.png")
        )


def create_comparison_grid(
    images: list,
    ncols: int = 4,
    padding: int = 2,
) -> torch.Tensor:
    """
    Create a grid of images for comparison.
    
    Args:
        images: List of image tensors (each (3, H, W) or (1, 3, H, W))
        ncols: Number of columns in grid
        padding: Padding between images
        
    Returns:
        Grid image tensor (3, H_grid, W_grid)
    """
    # Normalize all images to same size
    # Use first image's size
    if images[0].dim() == 4:
        _, _, H, W = images[0].shape
        images = [img[0] for img in images]
    else:
        _, H, W = images[0].shape
    
    # Ensure all same size
    images = [torch.clamp(img, 0, 1) for img in images]
    
    nrows = (len(images) + ncols - 1) // ncols
    
    # Create grid
    grid_h = nrows * H + (nrows - 1) * padding
    grid_w = ncols * W + (ncols - 1) * padding
    grid = torch.zeros(3, grid_h, grid_w, device=images[0].device)
    
    for idx, img in enumerate(images):
        row = idx // ncols
        col = idx % ncols
        
        h_start = row * (H + padding)
        w_start = col * (W + padding)
        
        grid[:, h_start:h_start+H, w_start:w_start+W] = img
    
    return grid

