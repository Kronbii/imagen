"""
Unit tests for utility functions.
"""

import pytest
import torch
import numpy as np
from pathlib import Path

from utils.window_masks import extract_window_mask, extract_window_mask_batch
from utils.shadow_masks import extract_shadow_mask, extract_shadow_mask_batch
from utils.debug_visuals import (
    overlay_window_mask,
    overlay_shadow_mask,
    tensor_to_numpy,
)


class TestWindowMasks:
    """Tests for window mask extraction."""
    
    def test_extract_window_mask_single(self, image_size):
        """Test window mask extraction from single image."""
        H, W = image_size
        
        # Create dark image with bright window region
        dark_ambient = torch.zeros(3, H, W)
        dark_ambient[:, H//4:3*H//4, W//4:3*W//4] = 0.8  # Bright window
        
        mask = extract_window_mask(dark_ambient, brightness_threshold=0.6)
        
        assert mask.shape == (1, H, W)
        assert (mask >= 0).all()
        assert (mask <= 1).all()
    
    def test_extract_window_mask_batch(self, batch_size, image_size):
        """Test window mask extraction from batch."""
        H, W = image_size
        
        # Create batch of dark images
        dark_ambient = torch.zeros(batch_size, 3, H, W)
        dark_ambient[:, :, H//4:3*H//4, W//4:3*W//4] = 0.8
        
        mask = extract_window_mask(dark_ambient, brightness_threshold=0.6)
        
        assert mask.shape == (batch_size, 1, H, W)
        assert (mask >= 0).all()
        assert (mask <= 1).all()
    
    def test_extract_window_mask_batch_function(self, n_ambient, image_size):
        """Test batch window mask extraction function."""
        H, W = image_size
        
        # Create ambient stack
        ambient_stack = torch.rand(1, 3 * n_ambient, H, W)
        # Make first exposure darker
        ambient_stack[:, :3] *= 0.3
        
        mask = extract_window_mask_batch(ambient_stack, n_ambient)
        
        assert mask.shape == (1, 1, H, W)
        assert (mask >= 0).all()
        assert (mask <= 1).all()


class TestShadowMasks:
    """Tests for shadow mask extraction."""
    
    def test_extract_shadow_mask_single(self, image_size):
        """Test shadow mask extraction from single image."""
        H, W = image_size
        
        # Create bright image with dark shadow region
        bright_ambient = torch.ones(3, H, W) * 0.8
        bright_ambient[:, :H//2, :W//2] = 0.1  # Dark shadow
        
        mask = extract_shadow_mask(bright_ambient, darkness_threshold=0.15)
        
        assert mask.shape == (1, H, W)
        assert (mask >= 0).all()
        assert (mask <= 1).all()
    
    def test_extract_shadow_mask_batch(self, batch_size, image_size):
        """Test shadow mask extraction from batch."""
        H, W = image_size
        
        bright_ambient = torch.ones(batch_size, 3, H, W) * 0.8
        bright_ambient[:, :, :H//2, :W//2] = 0.1
        
        mask = extract_shadow_mask(bright_ambient, darkness_threshold=0.15)
        
        assert mask.shape == (batch_size, 1, H, W)
        assert (mask >= 0).all()
        assert (mask <= 1).all()
    
    def test_extract_shadow_mask_batch_function(self, n_ambient, image_size):
        """Test batch shadow mask extraction function."""
        H, W = image_size
        
        # Create ambient stack
        ambient_stack = torch.rand(1, 3 * n_ambient, H, W)
        # Make last exposure brighter
        ambient_stack[:, -3:] *= 1.5
        ambient_stack = torch.clamp(ambient_stack, 0, 1)
        
        mask = extract_shadow_mask_batch(ambient_stack, n_ambient)
        
        assert mask.shape == (1, 1, H, W)
        assert (mask >= 0).all()
        assert (mask <= 1).all()


class TestDebugVisuals:
    """Tests for debug visualization utilities."""
    
    def test_overlay_window_mask(self, target_image, window_mask):
        """Test window mask overlay."""
        overlay = overlay_window_mask(target_image, window_mask)
        
        assert overlay.shape == target_image.shape
        assert (overlay >= 0).all()
        assert (overlay <= 1).all()
    
    def test_overlay_shadow_mask(self, target_image, shadow_mask):
        """Test shadow mask overlay."""
        overlay = overlay_shadow_mask(target_image, shadow_mask)
        
        assert overlay.shape == target_image.shape
        assert (overlay >= 0).all()
        assert (overlay <= 1).all()
    
    def test_tensor_to_numpy(self, target_image):
        """Test tensor to numpy conversion."""
        np_array = tensor_to_numpy(target_image)
        
        assert isinstance(np_array, np.ndarray)
        assert np_array.dtype == np.uint8
        assert len(np_array.shape) == 3  # (H, W, 3)
        assert (np_array >= 0).all()
        assert (np_array <= 255).all()

