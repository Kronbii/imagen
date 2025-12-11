"""
Core inference processor for Flambient Fusion Model.
Handles loading exposure stacks, running the model, and saving outputs.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Tuple, List
import warnings

import torch
import numpy as np

# Image loading
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

if not HAS_CV2 and not HAS_PIL:
    raise ImportError("Either cv2 or PIL is required for image loading")


def load_16bit_image(path: str) -> np.ndarray:
    """
    Load 16-bit PNG or TIFF image as float32 in [0, 1].
    
    Args:
        path: Path to image file
        
    Returns:
        Image array (H, W, 3) in float32, normalized to [0, 1]
    """
    if HAS_CV2:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to load image: {path}")
        # Convert BGR to RGB
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Normalize to [0, 1]
        if img.dtype == np.uint16:
            img = img.astype(np.float32) / 65535.0
        elif img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        else:
            img = img.astype(np.float32)
    elif HAS_PIL:
        with Image.open(path) as pil_img:
            img = np.array(pil_img)
        if img.dtype == np.uint16:
            img = img.astype(np.float32) / 65535.0
        elif img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        else:
            img = img.astype(np.float32)
    
    # Ensure 3 channels
    if len(img.shape) == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    
    return img


def compute_luminance(img: np.ndarray) -> float:
    """Compute mean luminance of an image."""
    weights = np.array([0.2126, 0.7152, 0.0722])
    luminance = np.sum(img * weights, axis=-1)
    return float(np.mean(luminance))


def extract_ev_from_filename(filepath: str) -> float:
    """
    Extract EV value from filename.
    
    Handles formats like:
    - ev-6.png, ev-3.png, ev+0.png, ev+3.png, ev+6.png
    - ev-6.0.png, ev+3.0.png
    - image_ev-6.png
    
    Args:
        filepath: Path to file
        
    Returns:
        EV value (float), defaults to 0.0 if not found
    """
    import re
    from pathlib import Path
    
    filename = Path(filepath).stem.lower()
    
    # Pattern: ev followed by optional + or -, then number
    pattern = r'ev([+-]?)(\d+(?:\.\d+)?)'
    match = re.search(pattern, filename)
    
    if match:
        sign = match.group(1)
        value = float(match.group(2))
        if sign == '-':
            return -value
        else:
            return value
    
    return 0.0


def sort_by_exposure(images: List[Tuple[str, np.ndarray]]) -> List[Tuple[str, np.ndarray]]:
    """
    Sort images by EV value from filename, fallback to luminance.
    
    Args:
        images: List of (path, image_array) tuples
        
    Returns:
        Sorted list (darkest/lowest EV to brightest/highest EV)
    """
    # Try to extract EV from filenames first
    with_ev = []
    for path, img in images:
        ev = extract_ev_from_filename(path)
        with_ev.append((path, img, ev))
    
    # Sort by EV if we found EV values in filenames
    if any(ev != 0.0 for _, _, ev in with_ev) or len(set(ev for _, _, ev in with_ev)) > 1:
        sorted_items = sorted(with_ev, key=lambda x: x[2])
        return [(path, img) for path, img, _ in sorted_items]
    
    # Fallback: sort by luminance
    with_luminance = [(path, img, compute_luminance(img)) for path, img in images]
    sorted_items = sorted(with_luminance, key=lambda x: x[2])
    return [(path, img) for path, img, _ in sorted_items]


class FlambientInferenceProcessor:
    """
    Inference processor for Flambient Fusion Model.
    Handles loading exposure stacks, running inference, and saving results.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        config: Optional[Dict] = None,
    ):
        """
        Initialize processor.
        
        Args:
            model: Trained FlambientFusionModel instance
            device: Device to run inference on
            config: Optional configuration dictionary
        """
        self.model = model
        self.device = device
        self.config = config or {}
        
        # Model settings from config
        self.n_ambient = self.config.get('model', {}).get('n_ambient', 5)
        self.n_flash = self.config.get('model', {}).get('n_flash', 3)
        
        # Put model in eval mode
        self.model.eval()
    
    def load_exposure_stack(
        self,
        input_dir: str,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict]:
        """
        Load and organize exposure stacks from input directory.
        
        Args:
            input_dir: Directory containing exposure images
            
        Returns:
            ambient_tensor: Stacked ambient exposures (3*N_ambient, H, W)
            flash_tensor: Stacked flash exposures (3*N_flash, H, W) or None
            metadata: Dictionary with metadata
        """
        input_path = Path(input_dir)
        if not input_path.exists():
            raise ValueError(f"Input directory does not exist: {input_dir}")
        
        # Find all image files
        image_extensions = {'.png', '.tiff', '.tif', '.jpg', '.jpeg'}
        all_files = []
        for ext in image_extensions:
            all_files.extend(input_path.glob(f'*{ext}'))
            all_files.extend(input_path.glob(f'*{ext.upper()}'))
        
        if len(all_files) == 0:
            raise ValueError(f"No image files found in {input_dir}")
        
        # Separate ambient and flash by filename
        ambient_files = []
        flash_files = []
        
        for file_path in all_files:
            name_lower = file_path.stem.lower()
            
            # Check for flash indicators
            if any(token in name_lower for token in ['flash', 'strobe', 'flash_', '_flash']):
                flash_files.append(str(file_path))
            else:
                # Default to ambient if no flash indicator
                ambient_files.append(str(file_path))
        
        # Load ambient images
        ambient_images = []
        for path in ambient_files:
            try:
                img = load_16bit_image(path)
                ambient_images.append((path, img))
            except Exception as e:
                warnings.warn(f"Failed to load {path}: {e}")
        
        if len(ambient_images) == 0:
            raise ValueError("No valid ambient images found")
        
        # Sort ambient by exposure (darkest to brightest)
        ambient_images = sort_by_exposure(ambient_images)
        
        # Limit to n_ambient
        if len(ambient_images) > self.n_ambient:
            # Take evenly spaced samples
            indices = np.linspace(0, len(ambient_images) - 1, self.n_ambient, dtype=int)
            ambient_images = [ambient_images[i] for i in indices]
        elif len(ambient_images) < self.n_ambient:
            # Pad with last image
            while len(ambient_images) < self.n_ambient:
                ambient_images.append(ambient_images[-1])
        
        # Load flash images
        flash_images = []
        for path in flash_files:
            try:
                img = load_16bit_image(path)
                flash_images.append((path, img))
            except Exception as e:
                warnings.warn(f"Failed to load {path}: {e}")
        
        # Sort flash by exposure or filename
        if len(flash_images) > 0:
            flash_images = sort_by_exposure(flash_images)
            
            # Limit to n_flash
            if len(flash_images) > self.n_flash:
                indices = np.linspace(0, len(flash_images) - 1, self.n_flash, dtype=int)
                flash_images = [flash_images[i] for i in indices]
            elif len(flash_images) < self.n_flash:
                while len(flash_images) < self.n_flash:
                    flash_images.append(flash_images[-1])
        
        # Get dimensions from first ambient image
        _, first_img = ambient_images[0]
        H, W = first_img.shape[:2]
        
        # Stack ambient images: (N, H, W, 3) -> (3*N, H, W)
        ambient_stack = np.concatenate([img for _, img in ambient_images], axis=-1)
        ambient_stack = np.transpose(ambient_stack, (2, 0, 1))  # (3*N, H, W)
        ambient_tensor = torch.from_numpy(ambient_stack).float()
        
        # Stack flash images if available
        flash_tensor = None
        if len(flash_images) > 0:
            flash_stack = np.concatenate([img for _, img in flash_images], axis=-1)
            flash_stack = np.transpose(flash_stack, (2, 0, 1))  # (3*N, H, W)
            flash_tensor = torch.from_numpy(flash_stack).float()
        else:
            # Create zero tensor for no-flash case
            flash_tensor = torch.zeros(3 * self.n_flash, H, W, dtype=torch.float32)
        
        # Metadata
        metadata = {
            'n_ambient_loaded': len(ambient_images),
            'n_flash_loaded': len(flash_images),
            'ambient_paths': [path for path, _ in ambient_images],
            'flash_paths': [path for path, _ in flash_images] if flash_images else [],
            'flash_available': len(flash_images) > 0,
            'image_size': (H, W),
        }
        
        return ambient_tensor, flash_tensor, metadata
    
    def run_model(
        self,
        ambient: torch.Tensor,
        flash: Optional[torch.Tensor],
        flash_available: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Run model inference.
        
        Args:
            ambient: Ambient stack tensor (3*N_ambient, H, W)
            flash: Flash stack tensor (3*N_flash, H, W) or None
            flash_available: Optional flag indicating flash availability
            
        Returns:
            final_output: Final tone-mapped output (3, H, W)
            base_output: Base linear output (3, H, W)
            tone_map: Dictionary with tone mapping info
        """
        # Move to device
        ambient = ambient.to(self.device)
        if flash is not None:
            flash = flash.to(self.device)
        else:
            # Create zero tensor
            _, H, W = ambient.shape
            flash = torch.zeros(3 * self.n_flash, H, W, device=self.device, dtype=ambient.dtype)
        
        # Add batch dimension
        ambient = ambient.unsqueeze(0)  # (1, 3*N, H, W)
        flash = flash.unsqueeze(0)      # (1, 3*N, H, W)
        
        # Determine flash availability
        if flash_available is None:
            flash_available = not torch.all(flash == 0)
        
        flash_available_tensor = torch.tensor([1.0 if flash_available else 0.0], device=self.device)
        lights_on_tensor = torch.tensor([1.0], device=self.device)  # Default assumption
        
        # Run inference
        with torch.no_grad():
            final, base_linear, tone_map = self.model(
                ambient,
                flash,
                flash_available=flash_available_tensor,
                lights_on=lights_on_tensor,
            )
        
        # Remove batch dimension
        final = final.squeeze(0)  # (3, H, W)
        base_linear = base_linear.squeeze(0)  # (3, H, W)
        
        return final, base_linear, tone_map
    
    def postprocess_and_save(
        self,
        final_output: torch.Tensor,
        out_dir: str,
        base_output: Optional[torch.Tensor] = None,
        tone_map: Optional[Dict] = None,
    ):
        """
        Post-process and save inference results.
        
        Args:
            final_output: Final output tensor (3, H, W)
            out_dir: Output directory
            base_output: Optional base linear output (3, H, W)
            tone_map: Optional tone mapping dictionary
        """
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        
        # Clamp to [0, 1]
        final_clamped = torch.clamp(final_output, 0, 1)
        
        # Convert to numpy
        final_np = final_clamped.cpu().numpy()
        # (3, H, W) -> (H, W, 3)
        final_np = np.transpose(final_np, (1, 2, 0))
        
        # Save 16-bit linear PNG
        final_16bit = (final_np * 65535.0).astype(np.uint16)
        if HAS_CV2:
            # OpenCV uses BGR
            final_16bit_bgr = cv2.cvtColor(final_16bit, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_path / "final_16bit.png"), final_16bit_bgr)
        elif HAS_PIL:
            pil_img = Image.fromarray(final_16bit)
            pil_img.save(str(out_path / "final_16bit.png"))
        
        # Create 8-bit sRGB preview (gamma 2.2)
        final_srgb = np.power(final_np, 1.0 / 2.2)  # Apply gamma
        final_srgb = (final_srgb * 255.0).astype(np.uint8)
        
        if HAS_CV2:
            final_srgb_bgr = cv2.cvtColor(final_srgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_path / "final_preview_srgb.png"), final_srgb_bgr)
        elif HAS_PIL:
            pil_img = Image.fromarray(final_srgb)
            pil_img.save(str(out_path / "final_preview_srgb.png"))
        
        # Save base linear output if provided
        if base_output is not None:
            base_clamped = torch.clamp(base_output, 0, 1)
            base_np = base_clamped.cpu().numpy()
            base_np = np.transpose(base_np, (1, 2, 0))
            base_16bit = (base_np * 65535.0).astype(np.uint16)
            
            if HAS_CV2:
                base_16bit = (base_np * 65535.0).astype(np.uint16)
                base_16bit_bgr = cv2.cvtColor(base_16bit, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_path / "base_linear_16bit.png"), base_16bit_bgr)
            elif HAS_PIL:
                pil_img = Image.fromarray(base_16bit)
                pil_img.save(str(out_path / "base_linear_16bit.png"))
        
        # Save tone map if provided
        if tone_map is not None:
            tone_map_path = out_path / "tone_map.npy"
            # Save as numpy dict
            tone_map_np = {
                'a': tone_map['a'].cpu().numpy() if isinstance(tone_map['a'], torch.Tensor) else tone_map['a'],
                'b': tone_map['b'].cpu().numpy() if isinstance(tone_map['b'], torch.Tensor) else tone_map['b'],
            }
            np.save(str(tone_map_path), tone_map_np)
    
    def process_folder(
        self,
        input_dir: str,
        output_dir: str,
    ) -> Dict:
        """
        High-level convenience function to process a folder.
        
        Args:
            input_dir: Input directory with exposure stacks
            output_dir: Output directory for results
            
        Returns:
            Dictionary with processing metadata
        """
        # Load exposure stacks
        ambient, flash, metadata = self.load_exposure_stack(input_dir)
        
        # Run model
        final, base_linear, tone_map = self.run_model(
            ambient,
            flash,
            flash_available=metadata['flash_available'],
        )
        
        # Save results
        self.postprocess_and_save(
            final,
            output_dir,
            base_output=base_linear,
            tone_map=tone_map,
        )
        
        return {
            **metadata,
            'output_dir': output_dir,
            'success': True,
        }

