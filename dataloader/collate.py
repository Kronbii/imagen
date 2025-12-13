"""
Custom collate function for variable-length sets.
"""

import torch
from typing import List, Dict, Any


def collate_multi_set(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Custom collate function for MultiSetDataset.
    
    Because Na/Nf/Nl vary per sample, we return a list of samples
    rather than stacking into batches. This preserves the variable-length
    nature of the sets.
    
    Args:
        batch: List of samples from Dataset.__getitem__()
        
    Returns:
        List of samples (unchanged, since we can't batch variable-length sequences)
    """
    # Simply return the batch as-is
    # The DataLoader will handle batching by returning a list
    return batch


def collate_multi_set_padded(
    batch: List[Dict[str, Any]],
    pad_value: float = 0.0
) -> Dict[str, Any]:
    """
    Alternative collate function that pads sets to same length.
    
    Pads each set (ambient, flash, lights_on) to the maximum length in the batch.
    This allows batching but may waste memory.
    
    Args:
        batch: List of samples from Dataset.__getitem__()
        pad_value: Value to use for padding (default: 0.0)
        
    Returns:
        Dictionary with batched tensors
    """
    if not batch:
        return {}
    
    # Find maximum lengths for each set
    max_ambient = max(len(sample["ambient"]) for sample in batch)
    max_flash = max(len(sample["flash"]) for sample in batch)
    max_lights_on = max(len(sample["lights_on"]) for sample in batch)
    
    # Get target shape from first sample
    target_shape = batch[0]["target"].shape
    C, H, W = target_shape
    
    # Pad and stack each set
    padded_ambient = []
    padded_flash = []
    padded_lights_on = []
    targets = []
    metas = []
    
    for sample in batch:
        # Pad ambient
        ambient = sample["ambient"]
        if len(ambient) < max_ambient:
            padding = torch.full(
                (max_ambient - len(ambient), C, H, W),
                pad_value,
                dtype=ambient.dtype
            )
            ambient = torch.cat([ambient, padding], dim=0)
        padded_ambient.append(ambient)
        
        # Pad flash
        flash = sample["flash"]
        if len(flash) < max_flash:
            padding = torch.full(
                (max_flash - len(flash), C, H, W),
                pad_value,
                dtype=flash.dtype
            )
            flash = torch.cat([flash, padding], dim=0)
        padded_flash.append(flash)
        
        # Pad lights_on
        lights_on = sample["lights_on"]
        if len(lights_on) < max_lights_on:
            padding = torch.full(
                (max_lights_on - len(lights_on), C, H, W),
                pad_value,
                dtype=lights_on.dtype
            )
            lights_on = torch.cat([lights_on, padding], dim=0)
        padded_lights_on.append(lights_on)
        
        targets.append(sample["target"])
        metas.append(sample["meta"])
    
    # Stack into batches
    return {
        "ambient": torch.stack(padded_ambient, dim=0),  # (B, max_Na, C, H, W)
        "flash": torch.stack(padded_flash, dim=0),      # (B, max_Nf, C, H, W)
        "lights_on": torch.stack(padded_lights_on, dim=0),  # (B, max_Nl, C, H, W)
        "target": torch.stack(targets, dim=0),          # (B, C, H, W)
        "meta": metas                                   # List of dicts
    }

