"""
Stage 4: PyTorch Data Loading Module

Loads preprocessed data from Stage 2 (inputs) and Stage 3 (targets) into PyTorch tensors.
"""

from .dataset import MultiSetDataset
from .loader import create_dataloader

__all__ = ["MultiSetDataset", "create_dataloader"]

