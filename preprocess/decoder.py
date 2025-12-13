"""
RAW file decoder module.

Decodes RAW files using rawpy and produces linear RGB output.
"""

from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import logging
import numpy as np
import rawpy

logger = logging.getLogger(__name__)


def decode_raw_to_linear(
    raw_path: Path,
    use_camera_wb: bool = True
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """
    Decode RAW file to linear RGB array.
    
    Processing steps:
    1. Decode RAW using rawpy
    2. Demosaic
    3. Output linear (no gamma, no auto-bright)
    4. Apply camera/as-shot white balance
    5. Convert to linear sRGB (matrix only, no gamma curve)
    
    Args:
        raw_path: Path to RAW file
        use_camera_wb: If True, use camera/as-shot WB; otherwise use daylight WB
        
    Returns:
        Tuple of (image_array, metadata_dict)
        - image_array: Linear RGB array in shape (H, W, 3), dtype float32, range [0, inf)
        - metadata_dict: Dictionary with processing metadata and warnings
        
    If decoding fails, returns (None, error_metadata_dict)
    """
    metadata = {
        "raw_path": str(raw_path),
        "warnings": [],
        "errors": []
    }
    
    try:
        # Open RAW file
        with rawpy.imread(str(raw_path)) as raw:
            # Get camera white balance multipliers
            if use_camera_wb:
                try:
                    wb = raw.camera_whitebalance
                    metadata["white_balance"] = "camera"
                    # Handle both numpy arrays and lists
                    if hasattr(wb, 'tolist'):
                        metadata["wb_multipliers"] = wb.tolist()
                    elif isinstance(wb, (list, tuple)):
                        metadata["wb_multipliers"] = list(wb)
                    else:
                        metadata["wb_multipliers"] = [float(x) for x in wb]
                except Exception as e:
                    logger.warning(f"Could not get camera WB for {raw_path}: {e}")
                    # Fallback to daylight WB
                    wb = raw.daylight_whitebalance
                    metadata["white_balance"] = "daylight_fallback"
                    metadata["warnings"].append(f"Camera WB unavailable, using daylight: {e}")
            else:
                wb = raw.daylight_whitebalance
                metadata["white_balance"] = "daylight"
            
            # Process to linear RGB
            # Parameters for linear output:
            # - gamma = (1, 1) means no gamma curve (linear)
            # - no_auto_bright = True disables auto brightness
            # - bright = 1.0 keeps brightness at 1.0
            # - output_color = rawpy.ColorSpace.sRGB converts to sRGB color space
            # - output_bps = 16 for 16-bit output
            # - use_camera_wb = False because we apply WB manually via wb parameter
            rgb = raw.postprocess(
                gamma=(1, 1),  # Linear (no gamma)
                no_auto_bright=True,  # Disable auto brightness
                bright=1.0,  # Brightness multiplier
                output_color=rawpy.ColorSpace.sRGB,  # sRGB color space
                output_bps=16,  # 16-bit output
                use_camera_wb=False,  # We'll apply WB via wb parameter
                user_wb=wb,  # Apply white balance multipliers
                demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,  # High-quality demosaicing
            )
            
            # Convert to float32 for processing
            # rawpy returns uint16, we convert to float in [0, 1] range
            rgb_float = rgb.astype(np.float32) / 65535.0
            
            # Note: rawpy already applies the sRGB color matrix during postprocess
            # when output_color=rawpy.ColorSpace.sRGB is used.
            # The output is linear sRGB (matrix applied, but no gamma curve due to gamma=(1,1))
            
            metadata["shape"] = list(rgb_float.shape)
            metadata["dtype"] = str(rgb_float.dtype)
            metadata["min_value"] = float(np.min(rgb_float))
            metadata["max_value"] = float(np.max(rgb_float))
            
            logger.debug(f"Decoded {raw_path.name}: shape={rgb_float.shape}, range=[{metadata['min_value']:.4f}, {metadata['max_value']:.4f}]")
            
            return rgb_float, metadata
            
    except Exception as e:
        error_msg = f"Failed to decode RAW file {raw_path}: {e}"
        logger.error(error_msg)
        metadata["errors"].append(error_msg)
        return None, metadata

