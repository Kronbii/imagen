"""
Optional downscaling for training efficiency.
"""

import logging
import numpy as np
from typing import Optional, Tuple, Dict, Any
from PIL import Image

logger = logging.getLogger(__name__)


def resize_image(
    image: np.ndarray,
    max_dim: int,
    resample: str = "lanczos"
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Resize image so longest side equals max_dim.
    
    Args:
        image: Image array, float32, shape (H, W, 3), range [0, 1]
        max_dim: Maximum dimension (longest side)
        resample: Resampling method ("lanczos" or "area")
        
    Returns:
        Tuple of (resized_image, metadata)
        - resized_image: Resized image, same dtype and range
        - metadata: Dictionary with resize info
    """
    metadata = {
        "original_resolution": list(image.shape[:2]),
        "output_resolution": None,
        "resample_method": resample,
        "downscale_applied": False
    }
    
    height, width = image.shape[:2]
    original_max = max(height, width)
    
    if original_max <= max_dim:
        # No resize needed
        logger.debug(f"Image size {height}x{width} <= max_dim {max_dim}, no resize needed")
        metadata["output_resolution"] = metadata["original_resolution"]
        return image, metadata
    
    # Compute new dimensions maintaining aspect ratio
    if height > width:
        new_height = max_dim
        new_width = int(round(width * (max_dim / height)))
    else:
        new_width = max_dim
        new_height = int(round(height * (max_dim / width)))
    
    metadata["output_resolution"] = [new_height, new_width]
    metadata["downscale_applied"] = True
    
    # Convert to PIL Image for high-quality resampling
    # PIL expects uint8 in [0, 255] range
    image_uint8 = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil_image = Image.fromarray(image_uint8, mode="RGB")
    
    # Select resampling method
    if resample.lower() == "lanczos":
        pil_resample = Image.Resampling.LANCZOS
    elif resample.lower() == "area":
        pil_resample = Image.Resampling.BOX  # Area resampling
    else:
        logger.warning(f"Unknown resample method '{resample}', using LANCZOS")
        pil_resample = Image.Resampling.LANCZOS
    
    # Resize
    resized_pil = pil_image.resize((new_width, new_height), resample=pil_resample)
    
    # Convert back to float32
    resized_array = np.array(resized_pil, dtype=np.float32) / 255.0
    
    logger.debug(
        f"Resized image: {height}x{width} -> {new_height}x{new_width} "
        f"(method={resample})"
    )
    
    return resized_array, metadata

