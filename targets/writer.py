"""
PNG writing and manifest generation.
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
import numpy as np

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False

logger = logging.getLogger(__name__)


def write_png(
    image: np.ndarray,
    output_path: Path
) -> bool:
    """
    Write 16-bit linear RGB PNG.
    
    Args:
        image: Linear RGB image, float32, shape (H, W, 3), range [0, 1]
        output_path: Path to output PNG file
        
    Returns:
        True if successful, False otherwise
    """
    if not OPENCV_AVAILABLE:
        logger.error("OpenCV (cv2) is required for PNG writing. Install with: pip install opencv-python")
        return False
    
    try:
        # Check for invalid values
        if np.any(~np.isfinite(image)):
            logger.warning(
                f"Found invalid values (NaN/inf) in image before writing {output_path.name}. "
                "Replacing with 0."
            )
            image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Clamp to [0, 1]
        image_clamped = np.clip(image, 0.0, 1.0)
        
        # Convert to uint16: [0, 1] -> [0, 65535]
        image_uint16 = (np.nan_to_num(image_clamped, nan=0.0, posinf=1.0, neginf=0.0) * 65535.0).astype(np.uint16)
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # OpenCV expects BGR order, so convert from RGB
        image_bgr = cv2.cvtColor(image_uint16, cv2.COLOR_RGB2BGR)
        
        # Save with maximum PNG compression (lossless)
        success = cv2.imwrite(str(output_path), image_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        
        if success:
            logger.debug(f"Wrote PNG: {output_path}")
        else:
            logger.error(f"Failed to write PNG: {output_path}")
        
        return success
        
    except Exception as e:
        logger.error(f"Error writing PNG {output_path}: {e}", exc_info=True)
        return False


def _convert_to_json_serializable(obj):
    """
    Recursively convert numpy types and other non-serializable types to JSON-compatible types.
    
    Args:
        obj: Object to convert
        
    Returns:
        JSON-serializable object
    """
    import numpy as np
    
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: _convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, (bytes, bytearray)):
        return obj.decode('utf-8', errors='ignore')
    else:
        return obj


def write_group_manifest(
    group_id: str,
    group_output_dir: Path,
    group_result: Dict[str, Any]
) -> None:
    """
    Write per-group manifest JSON.
    
    Args:
        group_id: Group identifier
        group_output_dir: Output directory for the group
        group_result: Group processing result dictionary
    """
    manifest_path = group_output_dir / "manifest.json"
    
    manifest = {
        "group_id": group_id,
        "timestamp": datetime.now().isoformat(),
        **group_result
    }
    
    # Convert numpy types to JSON-serializable types
    manifest = _convert_to_json_serializable(manifest)
    
    try:
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        logger.debug(f"Wrote group manifest: {manifest_path}")
    except Exception as e:
        logger.error(f"Failed to write group manifest {manifest_path}: {e}", exc_info=True)


def write_global_manifest(
    output_root: Path,
    global_data: Dict[str, Any]
) -> None:
    """
    Write global manifest JSON.
    
    Args:
        output_root: Root output directory
        global_data: Global processing statistics
    """
    manifest_path = output_root / "manifest.json"
    
    manifest = {
        "timestamp": datetime.now().isoformat(),
        "total_groups": global_data.get("num_groups", 0),
        "processed": global_data.get("num_processed", 0),
        "failed": global_data.get("num_failed", 0),
        "warnings": global_data.get("warnings", []),
        "errors": global_data.get("errors", []),
        "groups": global_data.get("groups", [])
    }
    
    # Convert numpy types to JSON-serializable types
    manifest = _convert_to_json_serializable(manifest)
    
    try:
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        logger.debug(f"Wrote global manifest: {manifest_path}")
    except Exception as e:
        logger.error(f"Failed to write global manifest {manifest_path}: {e}", exc_info=True)

