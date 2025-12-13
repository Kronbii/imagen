"""
Lens correction module using lensfun.

Applies distortion, chromatic aberration, and vignetting correction.
"""

from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import logging
import numpy as np

try:
    import lensfunpy
    LENSFUN_AVAILABLE = True
except ImportError:
    LENSFUN_AVAILABLE = False
    lensfunpy = None

logger = logging.getLogger(__name__)


def apply_lens_correction(
    image: np.ndarray,
    raw_path: Path,
    exif_metadata: Optional[Dict[str, Any]] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Apply lens correction using lensfun.
    
    Corrections applied:
    - Distortion correction
    - Chromatic aberration correction
    - Vignetting correction
    
    Args:
        image: Linear RGB image array, shape (H, W, 3), dtype float32
        raw_path: Path to RAW file (for metadata extraction)
        exif_metadata: Optional EXIF metadata dict with camera/lens info
        
    Returns:
        Tuple of (corrected_image, correction_metadata)
        - corrected_image: Corrected image array (same shape and dtype)
        - correction_metadata: Dictionary with correction info and warnings
        
    If lensfun is unavailable or correction fails, returns original image with warning.
    """
    metadata = {
        "lensfun_available": LENSFUN_AVAILABLE,
        "correction_applied": False,
        "warnings": [],
        "errors": []
    }
    
    if not LENSFUN_AVAILABLE:
        metadata["warnings"].append("lensfunpy not available (likely Windows platform)")
        return image, metadata
    
    try:
        # Try to get camera and lens info from EXIF
        # For now, we'll attempt correction but gracefully handle missing profiles
        # In a production system, you'd extract camera/lens from EXIF metadata
        
        # lensfunpy requires:
        # - Camera make/model
        # - Lens make/model
        # - Focal length
        # - Aperture
        
        # Since we may not have all this info, we'll attempt correction
        # but skip if profile is not found
        
        # For now, return original image with a note that lens correction
        # requires proper camera/lens metadata extraction
        # This is a placeholder - in production you'd:
        # 1. Extract camera/lens from EXIF
        # 2. Query lensfun database
        # 3. Apply corrections if profile found
        
        metadata["warnings"].append(
            "Lens correction requires camera/lens metadata extraction from EXIF. "
            "Skipping correction (returning original image)."
        )
        
        # TODO: In production, implement:
        # - Extract camera make/model from EXIF
        # - Extract lens make/model from EXIF
        # - Extract focal length, aperture from EXIF
        # - Query lensfun database for profile
        # - Apply corrections if profile found
        
        return image, metadata
        
    except Exception as e:
        error_msg = f"Lens correction error: {e}"
        logger.warning(f"{error_msg} - returning original image")
        metadata["errors"].append(error_msg)
        metadata["warnings"].append("Lens correction failed, using original image")
        return image, metadata


def _extract_camera_lens_info(exif_metadata: Optional[Dict[str, Any]]) -> Optional[Dict[str, str]]:
    """
    Extract camera and lens information from EXIF metadata.
    
    Args:
        exif_metadata: EXIF metadata dictionary
        
    Returns:
        Dictionary with camera/lens info, or None if unavailable
    """
    if exif_metadata is None:
        return None
    
    # This would extract camera make/model, lens make/model, focal length, aperture
    # from the EXIF metadata structure
    # For now, return None as placeholder
    return None

