"""
Exposure normalization module.

Normalizes exposure across images within a set using robust percentile scaling.
"""

from typing import List, Tuple, Dict, Any
import logging
import numpy as np

logger = logging.getLogger(__name__)


def compute_normalization_scale_from_images(
    images: List[np.ndarray],
    percentile: float = 99.0,
    target: float = 0.95
) -> float:
    """
    Compute normalization scale factor for a set of images (memory-intensive version).
    
    Uses robust percentile to compute a shared scale factor that maps
    the percentile value to the target value.
    
    Args:
        images: List of linear RGB image arrays, shape (H, W, 3), dtype float32
        percentile: Percentile to use for scaling (default 99.0)
        target: Target value for the percentile (default 0.95)
        
    Returns:
        Scale factor to apply to all images in the set
    """
    if not images:
        return 1.0
    
    # Collect all pixel values from all images
    all_values = []
    for img in images:
        # Flatten image and collect all pixel values
        all_values.append(img.flatten())
    
    if not all_values:
        return 1.0
    
    # Concatenate all values
    combined = np.concatenate(all_values)
    
    # Compute percentile
    p_value = np.percentile(combined, percentile)
    
    if p_value <= 0:
        logger.warning(f"Percentile {percentile} value is {p_value}, using scale 1.0")
        return 1.0
    
    # Compute scale factor: target / percentile_value
    scale = target / p_value
    
    logger.debug(f"Normalization: percentile={percentile}% -> {p_value:.4f}, target={target}, scale={scale:.4f}")
    
    return scale


def normalize_images(
    images: List[np.ndarray],
    scale: float
) -> List[np.ndarray]:
    """
    Apply normalization scale to a list of images.
    
    Args:
        images: List of linear RGB image arrays
        scale: Scale factor to apply
        
    Returns:
        List of normalized image arrays
    """
    normalized = []
    for img in images:
        normalized_img = img * scale
        normalized.append(normalized_img)
    
    return normalized


def normalize_set(
    images: List[np.ndarray],
    percentile: float = 99.0,
    target: float = 0.95
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """
    Normalize a set of images using shared scale factor.
    
    Args:
        images: List of linear RGB image arrays, shape (H, W, 3), dtype float32
        percentile: Percentile to use for scaling (default 99.0)
        target: Target value for the percentile (default 0.95)
        
    Returns:
        Tuple of (normalized_images, metadata_dict)
        - normalized_images: List of normalized image arrays
        - metadata_dict: Dictionary with normalization info
    """
    metadata = {
        "percentile": percentile,
        "target": target,
        "num_images": len(images)
    }
    
    if not images:
        metadata["scale"] = 1.0
        metadata["warnings"] = ["No images to normalize"]
        return [], metadata
    
    # Compute shared scale factor
    scale = compute_normalization_scale_from_images(images, percentile, target)
    metadata["scale"] = float(scale)
    
    # Apply normalization
    normalized = normalize_images(images, scale)
    
    # Log statistics
    if normalized:
        min_val = min(np.min(img) for img in normalized)
        max_val = max(np.max(img) for img in normalized)
        metadata["min_value"] = float(min_val)
        metadata["max_value"] = float(max_val)
        logger.debug(f"Normalized {len(normalized)} images: scale={scale:.4f}, range=[{min_val:.4f}, {max_val:.4f}]")
    
    return normalized, metadata

