"""
HDRNet module for multi-exposure fusion using bilateral grids.

Implements bilateral grid-based neural network for learning professional
photo editing from multi-exposure real estate photography brackets.

Based on "Deep Bilateral Learning for Real-Time Image Enhancement" (SIGGRAPH 2017)
adapted for multi-exposure fusion with variable-length input sets.
"""

from hdrnet.model import HDRNet, create_model
from hdrnet.train import train_from_config
from hdrnet.inference import run_inference

__all__ = ["HDRNet", "create_model", "train_from_config", "run_inference"]
