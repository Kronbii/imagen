"""
PyTorch Dataset implementation for multi-set image data.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from dataloader.utils import (
    load_ingest_index,
    get_group_id_from_entry,
    sort_groups_deterministically,
    get_set_names
)
from dataloader.io import load_set_images, load_png_to_tensor

logger = logging.getLogger(__name__)


class MultiSetDataset(Dataset):
    """
    PyTorch Dataset for loading preprocessed multi-set image data.
    
    Loads:
    - Ambient, flash, and lights_on sets from Stage 2 (RAW preprocessing)
    - Target image from Stage 3 (target preprocessing)
    
    Returns dictionaries with tensors for each set and metadata.
    """
    
    def __init__(
        self,
        ingest_index_path: str,
        inputs_root: str,
        targets_root: str,
        target_max_dim: Optional[int] = None,
        max_images_per_set: Optional[int] = None,
    ):
        """
        Initialize dataset.
        
        Args:
            ingest_index_path: Path to ingestion index JSON (Stage 1 output)
            inputs_root: Root directory for preprocessed inputs (Stage 2 output)
            targets_root: Root directory for preprocessed targets (Stage 3 output)
            target_max_dim: Optional maximum image dimension for training-time
                loading. If set, targets are downscaled to this max dimension and
                input sets are resized to match target size.
            max_images_per_set: Optional cap on number of frames loaded from each
                set (ambient/flash/lights_on) per sample.
        """
        self.ingest_index_path = Path(ingest_index_path)
        self.inputs_root = Path(inputs_root)
        self.targets_root = Path(targets_root)
        self.target_max_dim = target_max_dim
        self.max_images_per_set = max_images_per_set
        
        # Load and sort entries deterministically
        entries = load_ingest_index(self.ingest_index_path)
        self.entries = sort_groups_deterministically(entries)
        
        # Extract group IDs
        self.group_ids = [get_group_id_from_entry(entry) for entry in self.entries]
        
        logger.info(
            f"Initialized MultiSetDataset: {len(self.group_ids)} groups, "
            f"inputs_root={self.inputs_root}, targets_root={self.targets_root}, "
            f"target_max_dim={self.target_max_dim}, "
            f"max_images_per_set={self.max_images_per_set}"
        )
        
        # Validate that required directories exist
        if not self.inputs_root.exists():
            raise FileNotFoundError(f"Inputs root directory not found: {self.inputs_root}")
        if not self.targets_root.exists():
            raise FileNotFoundError(f"Targets root directory not found: {self.targets_root}")
    
    def __len__(self) -> int:
        """Return number of groups in dataset."""
        return len(self.group_ids)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample (group) from the dataset.
        
        Args:
            idx: Index of the group
            
        Returns:
            Dictionary with keys:
            - "ambient": Tensor (Na, C, H, W)
            - "flash": Tensor (Nf, C, H, W)
            - "lights_on": Tensor (Nl, C, H, W)
            - "target": Tensor (C, H, W)
            - "meta": Dictionary with metadata
        """
        if idx < 0 or idx >= len(self.group_ids):
            raise IndexError(f"Index {idx} out of range [0, {len(self.group_ids)})")
        
        group_id = self.group_ids[idx]
        entry = self.entries[idx]
        
        # Build paths (entry-level override paths support merged multi-root datasets)
        group_input_dir = (
            Path(entry["input_group_dir"])
            if entry.get("input_group_dir")
            else self.inputs_root / group_id
        )
        group_target_dir = (
            Path(entry["target_group_dir"])
            if entry.get("target_group_dir")
            else self.targets_root / group_id
        )
        target_path = group_target_dir / "target.png"
        
        # Validate target exists (mandatory)
        if not target_path.exists():
            raise FileNotFoundError(
                f"Target PNG not found for group {group_id}: {target_path}"
            )
        
        # Load target first to get dimensions
        target_tensor = load_png_to_tensor(target_path)
        _, height, width = target_tensor.shape

        # Optional training-time downscale for large-resolution datasets
        if self.target_max_dim and max(height, width) > self.target_max_dim:
            scale = self.target_max_dim / float(max(height, width))
            resized_h = max(1, int(round(height * scale)))
            resized_w = max(1, int(round(width * scale)))
            target_tensor = F.interpolate(
                target_tensor.unsqueeze(0),
                size=(resized_h, resized_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            _, height, width = target_tensor.shape
        
        # Load sets - resize during loading for memory efficiency
        set_names = get_set_names()
        set_tensors = {}
        
        for set_name in set_names:
            set_dir = group_input_dir / set_name
            # Pass target_size to resize during loading (memory-efficient)
            set_tensor = load_set_images(
                set_dir, 
                group_id, 
                set_name,
                target_size=(height, width),
                max_images=self.max_images_per_set,
            )
            
            # If empty tensor, create properly shaped empty tensor with target dimensions
            if set_tensor.shape[0] == 0:
                set_tensor = torch.empty((0, 3, height, width), dtype=torch.float32)
            else:
                # Validate channel count and dimensions
                _, c, h, w = set_tensor.shape
                if c != 3:
                    raise ValueError(
                        f"Invalid channel count in {set_name} for group {group_id}: "
                        f"expected 3, got {c}"
                    )
                if h != height or w != width:
                    # This should not happen if resize worked correctly
                    raise ValueError(
                        f"Unexpected shape mismatch in {set_name} for group {group_id}: "
                        f"got ({h}, {w}), expected ({height}, {width})"
                    )
            
            set_tensors[set_name] = set_tensor
        
        # Build metadata
        meta = {
            "group_id": group_id,
            "num_ambient": set_tensors["ambient"].shape[0],
            "num_flash": set_tensors["flash"].shape[0],
            "num_lights_on": set_tensors["lights_on"].shape[0],
            "height": height,
            "width": width,
            # Pass through useful fields from ingestion index
            "listing": entry.get("listing"),
            "final_jpg": entry.get("final_jpg"),
            "input_group_dir": str(group_input_dir),
            "target_group_dir": str(group_target_dir),
        }
        
        # Return sample dictionary
        sample = {
            "ambient": set_tensors["ambient"],
            "flash": set_tensors["flash"],
            "lights_on": set_tensors["lights_on"],
            "target": target_tensor,
            "meta": meta
        }
        
        logger.debug(
            f"Loaded sample {idx} (group {group_id}): "
            f"ambient={sample['ambient'].shape}, flash={sample['flash'].shape}, "
            f"lights_on={sample['lights_on'].shape}, target={sample['target'].shape}"
        )
        
        return sample

