"""
Image I/O utilities for loading PNG files.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    try:
        import imageio
        IMAGEIO_AVAILABLE = True
    except ImportError:
        IMAGEIO_AVAILABLE = False

logger = logging.getLogger(__name__)


def load_png_to_tensor(
    png_path: Path,
    expected_shape: Optional[Tuple[int, int]] = None
) -> torch.Tensor:
    """
    Load 16-bit PNG and convert to PyTorch tensor.
    
    Args:
        png_path: Path to PNG file
        expected_shape: Optional (H, W) tuple to validate shape
        
    Returns:
        Tensor of shape (C, H, W), dtype float32, range [0, 1]
        
    Raises:
        FileNotFoundError: If PNG file doesn't exist
        ValueError: If image shape is invalid
    """
    if not png_path.exists():
        raise FileNotFoundError(f"PNG file not found: {png_path}")
    
    # Load image using Pillow or imageio
    if PIL_AVAILABLE:
        with Image.open(png_path) as img:
            img_array = np.array(img, dtype=np.uint16)
    elif IMAGEIO_AVAILABLE:
        img_array = imageio.imread(str(png_path))
        if img_array.dtype != np.uint16:
            # Convert to uint16 if needed
            if img_array.dtype == np.uint8:
                img_array = img_array.astype(np.uint16) * 256
            else:
                img_array = (img_array * 65535.0).astype(np.uint16)
    else:
        raise ImportError("Neither PIL nor imageio available for PNG loading")
    
    # Validate shape
    if len(img_array.shape) != 3 or img_array.shape[2] != 3:
        raise ValueError(
            f"Expected RGB image (H, W, 3), got shape {img_array.shape} for {png_path}"
        )
    
    height, width, channels = img_array.shape
    
    # Validate expected shape if provided
    if expected_shape:
        exp_h, exp_w = expected_shape
        if height != exp_h or width != exp_w:
            raise ValueError(
                f"Image shape mismatch: expected {expected_shape}, got {(height, width)} for {png_path}"
            )
    
    # Convert to float32 and normalize to [0, 1]
    img_float = img_array.astype(np.float32) / 65535.0
    
    # Convert to channel-first (C, H, W)
    img_channel_first = np.transpose(img_float, (2, 0, 1))
    
    # Convert to PyTorch tensor
    tensor = torch.from_numpy(img_channel_first)
    
    return tensor


def load_set_images(
    set_dir: Path,
    group_id: str,
    set_name: str
) -> torch.Tensor:
    """
    Load all PNG images from a set directory.
    
    Args:
        set_dir: Directory containing PNG files for the set
        group_id: Group identifier (for error messages)
        set_name: Set name (for error messages)
        
    Returns:
        Tensor of shape (N, C, H, W) where N is number of images
        If directory is empty or missing, returns (0, C, H, W)
    """
    if not set_dir.exists():
        logger.debug(f"Set directory does not exist: {set_dir} for group {group_id}")
        # Return empty tensor - shape will be determined from target image
        return torch.empty((0, 3, 0, 0), dtype=torch.float32)
    
    # Find all PNG files and sort deterministically
    png_files = sorted(set_dir.glob("*.png"))
    
    if not png_files:
        logger.debug(f"Set directory is empty: {set_dir} for group {group_id}")
        # Return empty tensor - shape will be determined from target image
        return torch.empty((0, 3, 0, 0), dtype=torch.float32)
    
    # Load first image to get dimensions
    first_tensor = load_png_to_tensor(png_files[0])
    _, height, width = first_tensor.shape
    
    # Load all images
    tensors = []
    for png_file in png_files:
        try:
            tensor = load_png_to_tensor(png_file, expected_shape=(height, width))
            tensors.append(tensor)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load {png_file} for group {group_id}, set {set_name}: {e}"
            )
    
    if not tensors:
        return torch.empty((0, 3, height, width), dtype=torch.float32)
    
    # Stack into (N, C, H, W) tensor
    stacked = torch.stack(tensors, dim=0)
    
    logger.debug(
        f"Loaded {len(tensors)} images from {set_dir} for group {group_id}: "
        f"shape={stacked.shape}"
    )
    
    return stacked

