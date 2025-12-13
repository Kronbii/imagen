"""
Gamma and transfer function inversion for linearization.
"""

import logging
import numpy as np
from typing import Tuple, Dict, Any

logger = logging.getLogger(__name__)


def inverse_srgb_eotf(encoded: np.ndarray) -> np.ndarray:
    """
    Apply inverse sRGB EOTF (Electro-Optical Transfer Function).
    
    Converts from sRGB encoded values to linear light.
    
    Formula:
    - If value <= 0.04045: linear = value / 12.92
    - If value > 0.04045: linear = ((value + 0.055) / 1.055) ^ 2.4
    
    Args:
        encoded: Encoded sRGB values in range [0, 1]
        
    Returns:
        Linear light values in range [0, 1]
    """
    # Normalize to [0, 1] if needed
    if encoded.dtype != np.float32:
        encoded = encoded.astype(np.float32)
    
    if encoded.max() > 1.0:
        # Assume uint8 input, normalize
        encoded = encoded / 255.0
    
    # Apply inverse sRGB EOTF
    linear = np.where(
        encoded <= 0.04045,
        encoded / 12.92,
        ((encoded + 0.055) / 1.055) ** 2.4
    )
    
    return linear.astype(np.float32)


def linearize_image(
    image: np.ndarray,
    icc_profile_used: str,
    metadata: Dict[str, Any]
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Remove encoding gamma and convert to linear RGB.
    
    This inverts the transfer function (gamma curve) used for encoding,
    but does NOT attempt to undo artistic edits, tone curves, or contrast adjustments.
    
    Args:
        image: RGB image array, uint8, range [0, 255]
        icc_profile_used: String indicating ICC profile handling ("icc_transform", "assumed_srgb", etc.)
        metadata: Metadata dictionary to update
        
    Returns:
        Tuple of (linear_image, updated_metadata)
        - linear_image: Linear RGB array, float32, range [0, inf) (typically [0, 1])
        - updated_metadata: Metadata with linearization info
    """
    # Convert to float32 in [0, 1] range
    if image.dtype != np.float32:
        image_float = image.astype(np.float32) / 255.0
    else:
        image_float = image.copy()
    
    # Apply inverse transfer function based on ICC handling
    if "icc_transform" in icc_profile_used:
        # If we used ICC transform, the image is already in sRGB color space
        # but still has encoding gamma. Apply inverse sRGB EOTF.
        linear_image = inverse_srgb_eotf(image_float)
        transfer_function = "inverse_srgb_eotf"
    elif "assumed_srgb" in icc_profile_used:
        # Assumed sRGB, apply inverse sRGB EOTF
        linear_image = inverse_srgb_eotf(image_float)
        transfer_function = "inverse_srgb_eotf"
    else:
        # Unknown case, assume sRGB
        logger.warning(f"Unknown ICC handling '{icc_profile_used}', assuming sRGB")
        linear_image = inverse_srgb_eotf(image_float)
        transfer_function = "inverse_srgb_eotf"
        metadata["warnings"].append(f"Unknown ICC handling, assuming sRGB transfer function")
    
    # Update metadata
    metadata["transfer_function"] = transfer_function
    # Convert numpy scalars to native Python floats
    metadata["linear_range"] = [float(np.min(linear_image)), float(np.max(linear_image))]
    
    logger.debug(
        f"Linearized image: "
        f"range=[{metadata['linear_range'][0]:.4f}, {metadata['linear_range'][1]:.4f}], "
        f"transfer={transfer_function}"
    )
    
    return linear_image, metadata

