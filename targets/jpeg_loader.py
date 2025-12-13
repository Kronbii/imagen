"""
JPEG loading with ICC profile handling.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from io import BytesIO
import numpy as np
from PIL import Image, ImageCms

logger = logging.getLogger(__name__)


def load_jpeg_with_icc(
    jpeg_path: Path,
    base_path: Optional[Path] = None
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """
    Load JPEG file and handle ICC profile.
    
    Args:
        jpeg_path: Path to JPEG file (can be relative or absolute)
        base_path: Base path for resolving relative paths (from config root_dir)
        
    Returns:
        Tuple of (image_array, metadata_dict)
        - image_array: RGB array in shape (H, W, 3), dtype uint8, range [0, 255]
        - metadata_dict: Dictionary with ICC profile info and warnings
        
    If loading fails, returns (None, error_metadata_dict)
    """
    metadata = {
        "jpeg_path": str(jpeg_path),
        "icc_profile_used": None,
        "icc_profile_name": None,
        "warnings": [],
        "errors": []
    }
    
    try:
        # Resolve path
        if not jpeg_path.is_absolute() and base_path:
            resolved_path = base_path / jpeg_path
        else:
            resolved_path = Path(jpeg_path)
        
        if not resolved_path.exists():
            error_msg = f"JPEG file not found: {resolved_path}"
            logger.error(error_msg)
            metadata["errors"].append(error_msg)
            return None, metadata
        
        # Load JPEG with Pillow
        with Image.open(resolved_path) as img:
            # Get original mode
            original_mode = img.mode
            
            # Extract ICC profile if present
            icc_profile = img.info.get("icc_profile")
            
            if icc_profile:
                try:
                    # Try to parse ICC profile
                    # Handle both bytes and bytearray
                    if isinstance(icc_profile, (bytes, bytearray)):
                        icc_bytes = bytes(icc_profile)
                    else:
                        # Try to convert to bytes
                        icc_bytes = bytes(icc_profile)
                    
                    # Validate ICC profile header (should start with specific bytes)
                    if len(icc_bytes) < 128:
                        raise ValueError(f"ICC profile too short: {len(icc_bytes)} bytes")
                    
                    # Try to create profile from bytes
                    # ImageCms.getOpenProfile() can work with BytesIO
                    try:
                        icc_io = BytesIO(icc_bytes)
                        profile = ImageCms.getOpenProfile(icc_io)
                    except Exception as e:
                        # Try alternative method: write to temp file
                        try:
                            import tempfile
                            with tempfile.NamedTemporaryFile(delete=False, suffix='.icc') as tmp:
                                tmp.write(icc_bytes)
                                tmp_path = tmp.name
                            profile = ImageCms.getOpenProfile(tmp_path)
                            # Clean up temp file
                            import os
                            os.unlink(tmp_path)
                        except Exception as e2:
                            # Profile might be corrupted or in wrong format
                            raise ValueError(f"Invalid ICC profile format: {e}, {e2}")
                    
                    # Get profile description
                    try:
                        profile_desc = ImageCms.getProfileDescription(profile)
                        metadata["icc_profile_name"] = profile_desc
                        logger.debug(f"Found ICC profile: {profile_desc}")
                    except Exception as e:
                        logger.debug(f"Could not get ICC profile description: {e}")
                        metadata["icc_profile_name"] = "unknown"
                    
                    # Convert to RGB using ICC profile
                    # Create sRGB profile for output
                    try:
                        srgb_profile = ImageCms.createProfile("sRGB")
                        
                        # Determine input color space from image mode
                        # PIL modes: RGB, RGBA, L, LA, CMYK, etc.
                        input_colorspace = "RGB" if original_mode in ("RGB", "RGBA") else original_mode
                        
                        # Create transform from image ICC to sRGB
                        transform = ImageCms.buildTransform(
                            profile,
                            srgb_profile,
                            input_colorspace,
                            "RGB"
                        )
                        
                        # Apply transform
                        img_rgb = ImageCms.applyTransform(img, transform, inPlace=False)
                        metadata["icc_profile_used"] = "icc_transform"
                        logger.debug(f"Converted to RGB using ICC profile: {metadata['icc_profile_name']}")
                    except Exception as e:
                        # ICC transform failed, fall back to standard conversion
                        logger.warning(f"ICC transform failed for {resolved_path.name}: {e}")
                        metadata["warnings"].append(f"ICC transform failed: {e}")
                        if original_mode != "RGB":
                            img_rgb = img.convert("RGB")
                        else:
                            img_rgb = img.copy()
                        metadata["icc_profile_used"] = "assumed_srgb_fallback"
                    
                except Exception as e:
                    # ICC profile exists but couldn't be used
                    logger.warning(f"Could not use ICC profile for {resolved_path.name}: {e}")
                    metadata["warnings"].append(f"ICC profile present but unusable: {e}")
                    
                    # Fall back to standard conversion
                    if original_mode != "RGB":
                        img_rgb = img.convert("RGB")
                    else:
                        img_rgb = img.copy()
                    metadata["icc_profile_used"] = "assumed_srgb_fallback"
            else:
                # No ICC profile, assume sRGB
                if original_mode != "RGB":
                    img_rgb = img.convert("RGB")
                else:
                    img_rgb = img.copy()
                metadata["icc_profile_used"] = "assumed_srgb"
                logger.debug(f"No ICC profile found, assuming sRGB for {resolved_path.name}")
            
            # Convert to numpy array
            # PIL returns (H, W, 3) for RGB images
            img_array = np.array(img_rgb, dtype=np.uint8)
            
            # Verify shape
            if len(img_array.shape) != 3 or img_array.shape[2] != 3:
                error_msg = f"Unexpected image shape: {img_array.shape}, expected (H, W, 3)"
                logger.error(error_msg)
                metadata["errors"].append(error_msg)
                return None, metadata
            
            metadata["shape"] = list(img_array.shape)
            metadata["dtype"] = str(img_array.dtype)
            metadata["original_mode"] = original_mode
            
            logger.debug(
                f"Loaded JPEG {resolved_path.name}: "
                f"shape={img_array.shape}, mode={original_mode}, "
                f"ICC={metadata['icc_profile_used']}"
            )
            
            return img_array, metadata
            
    except Exception as e:
        error_msg = f"Failed to load JPEG {jpeg_path}: {e}"
        logger.error(error_msg, exc_info=True)
        metadata["errors"].append(error_msg)
        return None, metadata

