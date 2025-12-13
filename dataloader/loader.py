"""
DataLoader factory functions.
"""

import logging
from typing import Optional
import torch
from torch.utils.data import DataLoader

from dataloader.collate import collate_multi_set, collate_multi_set_padded

logger = logging.getLogger(__name__)


def create_dataloader(
    dataset: torch.utils.data.Dataset,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0,
    use_padded_collate: bool = False
) -> DataLoader:
    """
    Create a DataLoader for MultiSetDataset.
    
    Args:
        dataset: MultiSetDataset instance
        batch_size: Batch size (default: 1, since sets have variable length)
        shuffle: Whether to shuffle samples (default: False)
        num_workers: Number of worker processes (default: 0)
        use_padded_collate: If True, use padded collate to allow batching.
                           If False, return list of samples (default: False)
        
    Returns:
        DataLoader instance
    """
    # Select collate function
    if use_padded_collate:
        collate_fn = collate_multi_set_padded
        logger.info("Using padded collate function (allows batching)")
    else:
        collate_fn = collate_multi_set
        logger.info("Using list collate function (preserves variable lengths)")
    
    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),  # Pin memory if GPU available
        drop_last=False  # Don't drop last incomplete batch
    )
    
    logger.info(
        f"Created DataLoader: batch_size={batch_size}, shuffle={shuffle}, "
        f"num_workers={num_workers}"
    )
    
    return dataloader

