"""
Writer module for PNG output and manifest generation.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
import numpy as np
import json
from datetime import datetime

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

logger = logging.getLogger(__name__)


def write_png(
    image: np.ndarray,
    output_path: Path
) -> bool:
    """
    Write 16-bit linear RGB image to PNG file.
    
    Uses OpenCV for reliable 16-bit PNG writing, matching the working
    preprocessing prototype implementation.
    
    Args:
        image: Linear RGB image array, shape (H, W, 3), dtype float32, range [0, 1]
        output_path: Path to output PNG file
        
    Returns:
        True if successful, False otherwise
    """
    try:
        if not CV2_AVAILABLE:
            raise ImportError("OpenCV (cv2) is required for PNG writing. Install with: pip install opencv-python")
        
        # Check for invalid values and clean them up
        if np.any(~np.isfinite(image)):
            logger.warning(
                f"Found invalid values (NaN/inf) in image before writing {output_path.name}. "
                "Replacing with 0."
            )
            image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Clamp to [0, 1]
        image_clamped = np.clip(image, 0.0, 1.0)
        
        # Convert to uint16: [0, 1] -> [0, 65535]
        # Use np.nan_to_num to handle any remaining edge cases
        image_uint16 = (np.nan_to_num(image_clamped, nan=0.0, posinf=1.0, neginf=0.0) * 65535.0).astype(np.uint16)
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # OpenCV expects BGR order, so convert from RGB
        image_bgr = cv2.cvtColor(image_uint16, cv2.COLOR_RGB2BGR)
        
        # Save with maximum PNG compression (lossless)
        # compression level 3 is a good balance (0-9, where 9 is max compression)
        success = cv2.imwrite(str(output_path), image_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        
        if not success:
            raise IOError(f"cv2.imwrite returned False for {output_path}")
        
        logger.debug(f"Wrote PNG: {output_path}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to write PNG {output_path}: {e}")
        return False


def write_group_manifest(
    group_id: str,
    output_dir: Path,
    group_data: Dict[str, Any]
) -> None:
    """
    Write per-group manifest JSON.
    
    Args:
        group_id: Group identifier
        output_dir: Group output directory
        group_data: Dictionary with group processing data
    """
    manifest_path = output_dir / "manifest.json"
    
    manifest = {
        "group_id": group_id,
        "generated_at": datetime.now().isoformat(),
        "sets": {}
    }
    
    # Add set information
    for set_name in ["ambient", "flash", "lights_on"]:
        set_data = group_data.get("sets", {}).get(set_name, {})
        manifest["sets"][set_name] = {
            "num_images": set_data.get("num_processed", 0),
            "num_failed": set_data.get("num_failed", 0),
            "images": set_data.get("images", []),
            "warnings": set_data.get("warnings", []),
            "errors": set_data.get("errors", [])
        }
    
    # Write manifest
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    
    logger.debug(f"Wrote group manifest: {manifest_path}")


def write_global_manifest(
    output_root: Path,
    global_data: Dict[str, Any]
) -> None:
    """
    Write global manifest JSON.
    
    Args:
        output_root: Root output directory
        global_data: Dictionary with global processing data
    """
    manifest_path = output_root / "manifest.json"
    
    manifest = {
        "generated_at": datetime.now().isoformat(),
        "num_groups": global_data.get("num_groups", 0),
        "num_processed": global_data.get("num_processed", 0),
        "num_failed": global_data.get("num_failed", 0),
        "groups": global_data.get("groups", []),
        "warnings": global_data.get("warnings", []),
        "errors": global_data.get("errors", [])
    }
    
    # Write manifest
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    
    logger.info(f"Wrote global manifest: {manifest_path}")

