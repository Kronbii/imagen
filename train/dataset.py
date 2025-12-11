"""
Dataset and DataLoader for Flambient Fusion Model training.
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Callable

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

# Import mask extraction utilities
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.window_masks import extract_window_mask_batch
from utils.shadow_masks import extract_shadow_mask_batch

# Try to import image loading libraries
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def load_16bit_png(path: str) -> np.ndarray:
    """
    Load 16-bit PNG image.
    
    Args:
        path: Path to image file
        
    Returns:
        Image array in float32, normalized to [0, 1]
    """
    if HAS_CV2:
        # OpenCV loads 16-bit properly
        # For very large images, we can use cv2.IMREAD_REDUCED_COLOR_2 or similar
        # But for now, load full resolution and resize later (resize happens in __getitem__)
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
        # PIL can also load 16-bit
        with Image.open(path) as pil_img:
            img = np.array(pil_img)
        if img.dtype == np.uint16:
            img = img.astype(np.float32) / 65535.0
        elif img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        else:
            img = img.astype(np.float32)
    else:
        raise ImportError("Either cv2 or PIL is required for image loading")
    
    return img


class FlambientDataset(Dataset):
    """
    Dataset for Flambient Fusion Model training.
    
    Expected directory structure:
    data_root/
        scene_001/
            ambient/
                ev-1.5.png
                ev-1.0.png
                ev+0.0.png
                ev+1.0.png
                ev+1.5.png
            flash/
                flash_01.png
                flash_02.png
                flash_03.png
            target.png
            metadata.json (optional)
        scene_002/
            ...
    
    Or simpler flat structure with naming conventions.
    """
    
    def __init__(
        self,
        data_root: str,
        n_ambient: int = 5,
        n_flash: int = 3,
        max_flash_frames: Optional[int] = None,
        image_size: Optional[Tuple[int, int]] = None,
        augment: bool = True,
        scene_list: Optional[List[str]] = None,
        transform: Optional[Callable] = None,
        extract_masks: bool = False,
        window_threshold: float = 0.95,
        shadow_threshold: float = 0.1,
    ):
        """
        Args:
            data_root: Root directory containing scene folders
            n_ambient: Expected number of ambient exposures
            n_flash: Expected number of flash exposures (for backward compatibility)
            max_flash_frames: Maximum flash frames in dataset (auto-detected if None)
            image_size: Target image size (H, W) for resizing, None for original
            augment: Apply data augmentation
            scene_list: Optional list of scene names to include
            transform: Optional custom transform function
            extract_masks: Whether to extract window and shadow masks
            window_threshold: Luminance threshold for window mask extraction
            shadow_threshold: Luminance threshold for shadow mask extraction
        """
        super().__init__()
        
        self.data_root = Path(data_root)
        self.n_ambient = n_ambient
        self.n_flash = n_flash  # Keep for backward compatibility
        self.image_size = image_size
        self.augment = augment
        self.transform = transform
        self.extract_masks = extract_masks
        self.window_threshold = window_threshold
        self.shadow_threshold = shadow_threshold
        
        # Discover scenes
        self.scenes = self._discover_scenes(scene_list)
        
        if len(self.scenes) == 0:
            raise ValueError(f"No valid scenes found in {data_root}")
        
        # Auto-detect max_flash_frames if not provided
        if max_flash_frames is None:
            max_flash = max((len(scene['flash']) for scene in self.scenes if len(scene['flash']) > 0), default=0)
            self.max_flash_frames = max(max_flash, n_flash)  # At least n_flash
            print(f"Auto-detected max_flash_frames: {self.max_flash_frames}")
        else:
            self.max_flash_frames = max_flash_frames
    
    def _discover_scenes(
        self,
        scene_list: Optional[List[str]] = None,
    ) -> List[Dict[str, any]]:
        """
        Discover available scenes in data_root.
        
        Returns:
            List of scene dictionaries with paths
        """
        scenes = []
        
        if not self.data_root.exists():
            return scenes
        
        # Get directories to search
        if scene_list is not None:
            dirs_to_search = [self.data_root / s for s in scene_list]
        else:
            dirs_to_search = [d for d in self.data_root.iterdir() if d.is_dir()]
        
        for scene_dir in dirs_to_search:
            if not scene_dir.exists():
                continue
            
            scene_info = self._parse_scene_directory(scene_dir)
            if scene_info is not None:
                scenes.append(scene_info)
        
        return scenes
    
    def _parse_scene_directory(
        self,
        scene_dir: Path,
    ) -> Optional[Dict[str, any]]:
        """
        Parse a scene directory and extract file paths.
        
        Returns:
            Scene info dict or None if invalid
        """
        scene_info = {
            'name': scene_dir.name,
            'path': scene_dir,
            'ambient': [],
            'flash': [],
            'target': None,
            'metadata': {},
        }
        
        # Try structured format (ambient/, flash/ subdirs)
        ambient_dir = scene_dir / 'ambient'
        flash_dir = scene_dir / 'flash'
        
        if ambient_dir.exists():
            # Structured format
            ambient_files = list(ambient_dir.glob('*.png'))
            # Sort by EV value extracted from filename
            ambient_files = sorted(
                ambient_files,
                key=lambda x: self._extract_ev_from_filename(str(x))
            )
            scene_info['ambient'] = [str(f) for f in ambient_files]
            
            if flash_dir.exists():
                flash_files = sorted(flash_dir.glob('*.png'))
                scene_info['flash'] = [str(f) for f in flash_files]
            
            # Find target
            target_candidates = ['target.png', 'final.png', 'edited.png']
            for tc in target_candidates:
                target_path = scene_dir / tc
                if target_path.exists():
                    scene_info['target'] = str(target_path)
                    break
        else:
            # Flat format - look for naming patterns
            all_pngs = list(scene_dir.glob('*.png'))
            
            for png_file in all_pngs:
                name = png_file.stem.lower()
                
                # Ambient detection (ev patterns)
                if 'ev' in name or 'ambient' in name or 'bracket' in name:
                    scene_info['ambient'].append(str(png_file))
                # Flash detection
                elif 'flash' in name:
                    scene_info['flash'].append(str(png_file))
                # Target detection
                elif name in ['target', 'final', 'edited', 'output']:
                    scene_info['target'] = str(png_file)
            
            # Sort ambient by EV value extracted from filename
            scene_info['ambient'] = sorted(
                scene_info['ambient'],
                key=lambda x: self._extract_ev_from_filename(x)
            )
            scene_info['flash'] = sorted(scene_info['flash'])
        
        # Load metadata if available
        metadata_path = scene_dir / 'metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                scene_info['metadata'] = json.load(f)
        
        # Validate
        if len(scene_info['ambient']) == 0:
            return None
        if scene_info['target'] is None:
            return None
        
        return scene_info
    
    def _extract_ev_from_filename(self, filepath: str) -> float:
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
        # Matches: ev-6, ev+3, ev-6.0, ev+3.5, etc.
        pattern = r'ev([+-]?)(\d+(?:\.\d+)?)'
        match = re.search(pattern, filename)
        
        if match:
            sign = match.group(1)
            value = float(match.group(2))
            if sign == '-':
                return -value
            else:
                return value
        
        # Default to 0.0 if no EV found
        return 0.0
    
    def __len__(self) -> int:
        return len(self.scenes)
    
    def _load_and_stack_images(
        self,
        paths: List[str],
        n_expected: int,
        zero_pad: bool = False,
    ) -> torch.Tensor:
        """
        Load and stack multiple images.
        
        Args:
            paths: List of image paths
            n_expected: Expected number of images
            zero_pad: If True, pad with zeros instead of duplicating
            
        Returns:
            Stacked tensor (3*N, H, W)
        """
        images = []
        
        # Load actual images
        for path in paths:
            img = load_16bit_png(path)
            if len(img.shape) == 2:
                img = np.stack([img] * 3, axis=-1)
            images.append(img)
        
        # Get image dimensions for padding
        if len(images) > 0:
            h, w = images[0].shape[:2]
        else:
            h, w = self.image_size if self.image_size else (512, 512)
        
        # Pad if not enough images
        while len(images) < n_expected:
            if zero_pad:
                # Zero-pad for variable flash count handling
                images.append(np.zeros((h, w, 3), dtype=np.float32))
            else:
                # Duplicate last image (for ambient or backward compatibility)
                if len(images) > 0:
                    images.append(images[-1].copy())
                else:
                    images.append(np.zeros((h, w, 3), dtype=np.float32))
        
        # Resize if needed
        if self.image_size is not None:
            resized = []
            for img in images:
                if HAS_CV2:
                    img = cv2.resize(img, (self.image_size[1], self.image_size[0]))
                elif HAS_PIL:
                    pil_img = Image.fromarray((img * 255).astype(np.uint8))
                    pil_img = pil_img.resize((self.image_size[1], self.image_size[0]))
                    img = np.array(pil_img).astype(np.float32) / 255.0
                resized.append(img)
            images = resized
        
        # Stack: (N, H, W, 3) -> (3*N, H, W)
        stacked = np.concatenate(images, axis=-1)  # (H, W, 3*N)
        stacked = np.transpose(stacked, (2, 0, 1))  # (3*N, H, W)
        
        return torch.from_numpy(stacked).float()
    
    def _apply_augmentation(
        self,
        ambient: torch.Tensor,
        flash: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply data augmentation consistently to all inputs.
        
        Args:
            ambient: Ambient stack (3*N, H, W)
            flash: Flash stack (3*M, H, W)
            target: Target image (3, H, W)
            
        Returns:
            Augmented tensors
        """
        # Random horizontal flip
        if random.random() > 0.5:
            ambient = torch.flip(ambient, dims=[-1])
            flash = torch.flip(flash, dims=[-1])
            target = torch.flip(target, dims=[-1])
        
        # Random vertical flip
        if random.random() > 0.5:
            ambient = torch.flip(ambient, dims=[-2])
            flash = torch.flip(flash, dims=[-2])
            target = torch.flip(target, dims=[-2])
        
        # Random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            ambient = torch.rot90(ambient, k, dims=[-2, -1])
            flash = torch.rot90(flash, k, dims=[-2, -1])
            target = torch.rot90(target, k, dims=[-2, -1])
        
        # Random crop (if image is larger than target size)
        if self.image_size is not None:
            _, H, W = ambient.shape
            tH, tW = self.image_size
            
            if H > tH or W > tW:
                top = random.randint(0, max(0, H - tH))
                left = random.randint(0, max(0, W - tW))
                
                ambient = ambient[:, top:top+tH, left:left+tW]
                flash = flash[:, top:top+tH, left:left+tW]
                target = target[:, top:top+tH, left:left+tW]
        
        return ambient, flash, target
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a training sample.
        
        Returns:
            Dictionary with:
                - ambient_stack: (3*N_ambient, H, W)
                - flash_stack: (3*N_flash, H, W)
                - target: (3, H, W)
                - flash_available: 0 or 1
                - lights_on: 0 or 1 (from metadata)
                - scene_name: str
        """
        scene = self.scenes[idx]
        
        # Load ambient stack
        ambient = self._load_and_stack_images(
            scene['ambient'],
            self.n_ambient,
            zero_pad=False,  # Duplicate for ambient
        )
        
        # Load flash stack with variable count handling
        n_actual_flash = len(scene['flash'])
        if n_actual_flash > 0:
            # Limit to max_flash_frames if we have more
            flash_paths = scene['flash'][:self.max_flash_frames]
            n_loaded_flash = len(flash_paths)
            
            # Load flash images and zero-pad to max_flash_frames
            flash = self._load_and_stack_images(
                flash_paths,
                self.max_flash_frames,
                zero_pad=True,  # Zero-pad for variable flash count
            )
            flash_available = 1.0
            
            # Create flash_mask: 1 for valid frames, 0 for padded
            # Shape: (3*max_flash_frames,) - each RGB channel gets same mask
            flash_mask = torch.zeros(3 * self.max_flash_frames, dtype=torch.float32)
            flash_mask[:3 * n_loaded_flash] = 1.0
        else:
            # Create zero tensor for no-flash case
            _, H, W = ambient.shape
            flash = torch.zeros(3 * self.max_flash_frames, H, W, dtype=torch.float32)
            flash_mask = torch.zeros(3 * self.max_flash_frames, dtype=torch.float32)
            flash_available = 0.0
        
        # Load target
        target_img = load_16bit_png(scene['target'])
        if len(target_img.shape) == 2:
            target_img = np.stack([target_img] * 3, axis=-1)
        
        if self.image_size is not None:
            if HAS_CV2:
                target_img = cv2.resize(
                    target_img,
                    (self.image_size[1], self.image_size[0])
                )
            elif HAS_PIL:
                pil_img = Image.fromarray((target_img * 255).astype(np.uint8))
                pil_img = pil_img.resize((self.image_size[1], self.image_size[0]))
                target_img = np.array(pil_img).astype(np.float32) / 255.0
        
        target = torch.from_numpy(np.transpose(target_img, (2, 0, 1))).float()
        
        # Extract masks before augmentation (masks need to match input)
        window_mask = None
        shadow_mask = None
        
        if self.extract_masks:
            # Extract window mask from darkest ambient exposure
            window_mask = extract_window_mask_batch(
                ambient.unsqueeze(0),  # Add batch dimension
                self.n_ambient,
                brightness_threshold=self.window_threshold,
            ).squeeze(0)  # Remove batch dimension
            
            # Extract shadow mask from brightest ambient exposure
            shadow_mask = extract_shadow_mask_batch(
                ambient.unsqueeze(0),  # Add batch dimension
                self.n_ambient,
                darkness_threshold=self.shadow_threshold,
            ).squeeze(0)  # Remove batch dimension
        
        # Apply augmentation
        if self.augment:
            ambient, flash, target = self._apply_augmentation(
                ambient, flash, target
            )
            # Apply same augmentation to masks (expand to 3 channels for compatibility)
            if window_mask is not None:
                window_mask_3ch = window_mask.expand(3, -1, -1)
                window_mask_3ch, _, _ = self._apply_augmentation(
                    window_mask_3ch, flash, target
                )
                window_mask = window_mask_3ch[0:1]  # Take first channel back
            if shadow_mask is not None:
                shadow_mask_3ch = shadow_mask.expand(3, -1, -1)
                shadow_mask_3ch, _, _ = self._apply_augmentation(
                    shadow_mask_3ch, flash, target
                )
                shadow_mask = shadow_mask_3ch[0:1]
        
        # Apply custom transform
        if self.transform is not None:
            ambient, flash, target = self.transform(ambient, flash, target)
            if window_mask is not None:
                window_mask_3ch = window_mask.expand(3, -1, -1)
                window_mask_3ch, _, _ = self.transform(
                    window_mask_3ch, flash, target
                )
                window_mask = window_mask_3ch[0:1]
            if shadow_mask is not None:
                shadow_mask_3ch = shadow_mask.expand(3, -1, -1)
                shadow_mask_3ch, _, _ = self.transform(
                    shadow_mask_3ch, flash, target
                )
                shadow_mask = shadow_mask_3ch[0:1]
        
        # Get metadata
        metadata = scene.get('metadata', {})
        lights_on = float(metadata.get('lights_on', 1))
        
        result = {
            'ambient_stack': ambient,
            'flash_stack': flash,
            'target': target,
            'flash_available': torch.tensor(flash_available, dtype=torch.float32),
            'flash_mask': flash_mask,  # Mask for variable flash count
            'lights_on': torch.tensor(lights_on, dtype=torch.float32),
            'scene_name': scene['name'],
        }
        
        # Add masks if extracted
        if window_mask is not None:
            result['window_mask'] = window_mask
        if shadow_mask is not None:
            result['shadow_mask'] = shadow_mask
        
        return result


class FlambientDatasetFromList(Dataset):
    """
    Dataset that loads from an explicit list of file paths.
    Useful for more flexible data organization.
    """
    
    def __init__(
        self,
        samples: List[Dict[str, any]],
        n_ambient: int = 5,
        n_flash: int = 3,
        image_size: Optional[Tuple[int, int]] = None,
        augment: bool = True,
    ):
        """
        Args:
            samples: List of sample dicts with keys:
                - ambient: List of ambient image paths
                - flash: List of flash image paths
                - target: Target image path
                - metadata: Optional metadata dict
            n_ambient: Number of ambient exposures
            n_flash: Number of flash exposures
            image_size: Target image size
            augment: Apply augmentation
        """
        super().__init__()
        
        self.samples = samples
        self.n_ambient = n_ambient
        self.n_flash = n_flash
        self.image_size = image_size
        self.augment = augment
        
        # Reuse loading logic from main dataset
        self._base = FlambientDataset.__new__(FlambientDataset)
        self._base.n_ambient = n_ambient
        self._base.n_flash = n_flash
        self._base.image_size = image_size
        self._base.augment = augment
        self._base.transform = None
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # Create scene-like dict
        scene = {
            'name': f'sample_{idx}',
            'ambient': sample['ambient'],
            'flash': sample.get('flash', []),
            'target': sample['target'],
            'metadata': sample.get('metadata', {}),
        }
        
        # Use base dataset's loading logic
        ambient = self._base._load_and_stack_images(
            scene['ambient'], self.n_ambient
        )
        
        if len(scene['flash']) > 0:
            flash = self._base._load_and_stack_images(
                scene['flash'], self.n_flash
            )
            flash_available = 1.0
        else:
            _, H, W = ambient.shape
            flash = torch.zeros(3 * self.n_flash, H, W, dtype=torch.float32)
            flash_available = 0.0
        
        target_img = load_16bit_png(scene['target'])
        if len(target_img.shape) == 2:
            target_img = np.stack([target_img] * 3, axis=-1)
        
        if self.image_size is not None:
            if HAS_CV2:
                target_img = cv2.resize(
                    target_img,
                    (self.image_size[1], self.image_size[0])
                )
        
        target = torch.from_numpy(np.transpose(target_img, (2, 0, 1))).float()
        
        if self.augment:
            ambient, flash, target = self._base._apply_augmentation(
                ambient, flash, target
            )
        
        metadata = scene.get('metadata', {})
        
        return {
            'ambient_stack': ambient,
            'flash_stack': flash,
            'target': target,
            'flash_available': torch.tensor(flash_available),
            'lights_on': torch.tensor(float(metadata.get('lights_on', 1))),
            'scene_name': scene['name'],
        }


def create_dataloader(
    data_root: str,
    batch_size: int = 4,
    n_ambient: int = 5,
    n_flash: int = 3,
    max_flash_frames: Optional[int] = None,
    image_size: Optional[Tuple[int, int]] = (512, 512),
    augment: bool = True,
    num_workers: int = 4,
    shuffle: bool = True,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    extract_masks: bool = True,
    window_threshold: float = 0.6,
    shadow_threshold: float = 0.15,
) -> DataLoader:
    """
    Create a DataLoader for training.
    
    Args:
        data_root: Root directory with training data
        batch_size: Batch size
        n_ambient: Number of ambient exposures
        n_flash: Number of flash exposures
        image_size: Target image size (H, W)
        augment: Apply data augmentation
        num_workers: Number of data loading workers
        shuffle: Shuffle data
        pin_memory: Pin memory for faster GPU transfer
        prefetch_factor: Number of batches to prefetch per worker
        
    Returns:
        Configured DataLoader
    """
    dataset = FlambientDataset(
        data_root=data_root,
        n_ambient=n_ambient,
        n_flash=n_flash,
        max_flash_frames=max_flash_frames,
        image_size=image_size,
        augment=augment,
        extract_masks=extract_masks,
        window_threshold=window_threshold,
        shadow_threshold=shadow_threshold,
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        drop_last=True,
    )
    
    return dataloader


def create_train_val_dataloaders(
    data_root: str,
    val_split: float = 0.1,
    batch_size: int = 4,
    n_ambient: int = 5,
    n_flash: int = 3,
    image_size: Optional[Tuple[int, int]] = (512, 512),
    num_workers: int = 4,
    seed: int = 42,
    extract_masks: bool = True,
    window_threshold: float = 0.6,
    shadow_threshold: float = 0.15,
) -> Tuple[DataLoader, DataLoader, int]:
    """
    Create training and validation dataloaders with split.
    
    Args:
        data_root: Root directory
        val_split: Fraction for validation
        batch_size: Batch size
        n_ambient: Number of ambient exposures
        n_flash: Number of flash exposures
        image_size: Target image size
        num_workers: Number of workers
        seed: Random seed for reproducible split
        
    Returns:
        train_loader, val_loader
    """
    # Create full dataset
    full_dataset = FlambientDataset(
        data_root=data_root,
        n_ambient=n_ambient,
        n_flash=n_flash,
        max_flash_frames=max_flash_frames,
        image_size=image_size,
        augment=False,  # We'll handle augment separately
        extract_masks=extract_masks,
        window_threshold=window_threshold,
        shadow_threshold=shadow_threshold,
    )
    
    # Split indices
    n_total = len(full_dataset)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val
    
    # Random split
    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = torch.utils.data.random_split(
        range(n_total),
        [n_train, n_val],
        generator=generator,
    )
    
    # Create subsets with different augmentation settings
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices.indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices.indices)
    
    # Enable augmentation for training
    full_dataset.augment = True
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    # Disable augmentation for validation
    val_full_dataset = FlambientDataset(
        data_root=data_root,
        n_ambient=n_ambient,
        n_flash=n_flash,
        max_flash_frames=max_flash_frames,
        image_size=image_size,
        augment=False,
        extract_masks=extract_masks,
        window_threshold=window_threshold,
        shadow_threshold=shadow_threshold,
    )
    val_dataset_clean = torch.utils.data.Subset(
        val_full_dataset, val_indices.indices
    )
    
    val_loader = DataLoader(
        val_dataset_clean,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    
    # Get max_flash_frames from dataset
    max_flash_frames = full_dataset.max_flash_frames
    
    return train_loader, val_loader, max_flash_frames

