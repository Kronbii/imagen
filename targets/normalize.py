"""
Robust normalization for ML stability.
"""

import logging
import numpy as np
from typing import Tuple, Dict, Any

logger = logging.getLogger(__name__)


def normalize_image(
    image: np.ndarray,
    percentile: float = 99.0,
    target: float = 0.95
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """
    Normalize image using robust percentile scaling.
    
    This is for ML stability, not photometric accuracy.
    Scales the image so that the specified percentile maps to the target value.
    
    Args:
        image: Linear RGB image, float32, range [0, inf)
        percentile: Percentile to use for scaling (default 99.0)
        target: Target value for the percentile (default 0.95)
        
    Returns:
        Tuple of (normalized_image, scale_factor, metadata)
        - normalized_image: Normalized image, float32, range [0, 1] (clamped)
        - scale_factor: Scale factor applied
        - metadata: Dictionary with normalization info
    """
    metadata = {
        "percentile": percentile,
        "target": target,
        "scale": None,
        "percentile_value": None
    }
    
    # Compute percentile value
    percentile_value = np.percentile(image, percentile)
    # Convert to native Python float (not numpy float32/float64)
    percentile_value = float(percentile_value)
    metadata["percentile_value"] = percentile_value
    
    if percentile_value <= 0:
        logger.warning(
            f"Percentile {percentile} value is {percentile_value}, using scale 1.0"
        )
        scale = 1.0
        metadata["warnings"] = [f"Percentile value <= 0, no scaling applied"]
    else:
        # Compute scale factor: target / percentile_value
        scale = target / percentile_value
        logger.debug(
            f"Normalization: percentile={percentile}% -> {percentile_value:.4f}, "
            f"target={target}, scale={scale:.4f}"
        )
    
    # Convert to native Python float
    metadata["scale"] = float(scale)
    
    # Apply scaling
    normalized = image * scale
    
    # Clamp to [0, 1]
    normalized = np.clip(normalized, 0.0, 1.0)
    
    return normalized, scale, metadata

