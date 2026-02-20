"""
Image I/O utilities for loading PNG files.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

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
    
    # Convert to float32 and normalize to [0, 1] in one step to minimize memory
    # Use in-place operations where possible
    img_float = (img_array.astype(np.float32, copy=False) / 65535.0)
    
    # Delete uint16 array immediately to free memory
    del img_array
    
    # Convert to channel-first (C, H, W)
    img_channel_first = np.transpose(img_float, (2, 0, 1))
    
    # Delete intermediate array
    del img_float
    
    # Convert to PyTorch tensor (this creates a view if possible, otherwise a copy)
    tensor = torch.from_numpy(img_channel_first)
    
    return tensor


def load_set_images(
    set_dir: Path,
    group_id: str,
    set_name: str,
    target_size: Optional[Tuple[int, int]] = None,
    max_images: Optional[int] = None,
) -> torch.Tensor:
    """
    Load all PNG images from a set directory.
    
    Args:
        set_dir: Directory containing PNG files for the set
        group_id: Group identifier (for error messages)
        set_name: Set name (for error messages)
        target_size: Optional (H, W) tuple to resize images to during loading.
            If None, uses original dimensions. Resizing during loading is more
            memory-efficient than loading then resizing.
        max_images: Optional cap on number of images to load from this set.
            If set and the directory has more images, a deterministic subset is
            selected.
        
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

    # Optionally cap set size with deterministic coverage
    if max_images is not None and max_images > 0 and len(png_files) > max_images:
        if max_images == 1:
            png_files = [png_files[len(png_files) // 2]]
        else:
            step = (len(png_files) - 1) / float(max_images - 1)
            selected_indices = []
            for i in range(max_images):
                idx = int(round(i * step))
                if idx not in selected_indices:
                    selected_indices.append(idx)
            png_files = [png_files[i] for i in selected_indices]
    
    if not png_files:
        logger.debug(f"Set directory is empty: {set_dir} for group {group_id}")
        # Return empty tensor - shape will be determined from target image
        return torch.empty((0, 3, 0, 0), dtype=torch.float32)
    
    # Determine output dimensions
    num_images = len(png_files)
    
    if target_size is not None:
        output_height, output_width = target_size
    else:
        # Load first image to get dimensions
        first_tensor = load_png_to_tensor(png_files[0])
        _, output_height, output_width = first_tensor.shape
    
    if num_images == 0:
        return torch.empty((0, 3, output_height, output_width), dtype=torch.float32)
    
    # Pre-allocate output tensor to avoid intermediate list and reduce memory pressure
    output_tensor = torch.empty((num_images, 3, output_height, output_width), dtype=torch.float32)
    
    # Load and resize images one at a time, writing directly to pre-allocated tensor
    for i, png_file in enumerate(png_files):
        try:
            tensor = load_png_to_tensor(png_file)
            _, h, w = tensor.shape
            
            # Resize if needed
            if target_size is not None and (h != output_height or w != output_width):
                tensor = tensor.unsqueeze(0)  # (1, C, H, W)
                tensor = F.interpolate(
                    tensor,
                    size=(output_height, output_width),
                    mode='bilinear',
                    align_corners=False
                )
                tensor = tensor.squeeze(0)  # (C, H, W)
            elif target_size is None and (h != output_height or w != output_width):
                raise ValueError(
                    f"Image {png_file} has shape ({h}, {w}) but expected ({output_height}, {output_width})"
                )
            
            # Write directly to pre-allocated tensor
            output_tensor[i] = tensor
            # Explicitly delete to help GC free memory immediately
            del tensor
            # Force garbage collection for large images
            if i % 5 == 0:  # Every 5 images, trigger GC
                import gc
                gc.collect()
        except Exception as e:
            raise RuntimeError(
                f"Failed to load {png_file} for group {group_id}, set {set_name}: {e}"
            )
    
    stacked = output_tensor
    
    logger.debug(
        f"Loaded {num_images} images from {set_dir} for group {group_id}: "
        f"shape={stacked.shape}"
    )
    
    return stacked

