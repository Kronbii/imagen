"""
Unit tests for dataset loading.
"""

import pytest
import torch
import numpy as np
from pathlib import Path
import tempfile
import shutil

# Try to import image saving libraries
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

from train.dataset import FlambientDataset, load_16bit_png


@pytest.fixture
def mock_dataset_dir(temp_dir):
    """Create a mock dataset directory structure."""
    scene_dir = temp_dir / "scene_001"
    scene_dir.mkdir()
    
    # Create ambient subdirectory
    ambient_dir = scene_dir / "ambient"
    ambient_dir.mkdir()
    
    # Create flash subdirectory
    flash_dir = scene_dir / "flash"
    flash_dir.mkdir()
    
    # Create ambient images (16-bit PNGs)
    for i, ev in enumerate([-1.5, -1.0, 0.0, 1.0, 1.5]):
        img = np.random.rand(128, 128, 3).astype(np.float32)
        img_16bit = (img * 65535).astype(np.uint16)
        
        # Use OpenCV to save 16-bit PNGs (PIL has issues with 16-bit RGB)
        if HAS_CV2:
            # OpenCV uses BGR, so convert RGB to BGR
            img_bgr = cv2.cvtColor(img_16bit, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(ambient_dir / f"ev{ev}.png"), img_bgr)
        elif HAS_PIL:
            # Fallback: save as 8-bit if cv2 not available
            img_8bit = (img * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_8bit, mode='RGB')
            pil_img.save(ambient_dir / f"ev{ev}.png")
        else:
            raise ImportError("Need cv2 or PIL to save test images")
    
    # Create flash images
    for i in range(3):
        img = np.random.rand(128, 128, 3).astype(np.float32)
        img_16bit = (img * 65535).astype(np.uint16)
        
        if HAS_CV2:
            img_bgr = cv2.cvtColor(img_16bit, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(flash_dir / f"flash_{i:02d}.png"), img_bgr)
        elif HAS_PIL:
            img_8bit = (img * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_8bit, mode='RGB')
            pil_img.save(flash_dir / f"flash_{i:02d}.png")
        else:
            raise ImportError("Need cv2 or PIL to save test images")
    
    # Create target image
    target_img = np.random.rand(128, 128, 3).astype(np.float32)
    target_16bit = (target_img * 65535).astype(np.uint16)
    
    if HAS_CV2:
        target_bgr = cv2.cvtColor(target_16bit, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(scene_dir / "target.png"), target_bgr)
    elif HAS_PIL:
        target_8bit = (target_img * 255).astype(np.uint8)
        pil_img = Image.fromarray(target_8bit, mode='RGB')
        pil_img.save(scene_dir / "target.png")
    else:
        raise ImportError("Need cv2 or PIL to save test images")
    
    return temp_dir


class TestDataset:
    """Tests for FlambientDataset."""
    
    def test_dataset_initialization(self, mock_dataset_dir):
        """Test dataset can be initialized."""
        dataset = FlambientDataset(
            data_root=str(mock_dataset_dir),
            n_ambient=5,
            n_flash=3,
            image_size=(128, 128),
            augment=False,
        )
        
        assert len(dataset) > 0
    
    def test_dataset_getitem(self, mock_dataset_dir):
        """Test dataset __getitem__."""
        dataset = FlambientDataset(
            data_root=str(mock_dataset_dir),
            n_ambient=5,
            n_flash=3,
            image_size=(128, 128),
            augment=False,
            extract_masks=False,  # Disable masks for simpler test
        )
        
        if len(dataset) > 0:
            sample = dataset[0]
            
            assert 'ambient_stack' in sample
            assert 'flash_stack' in sample
            assert 'target' in sample
            assert 'flash_available' in sample
            assert 'lights_on' in sample
            assert 'scene_name' in sample
    
    def test_dataset_shapes(self, mock_dataset_dir):
        """Test dataset output shapes."""
        dataset = FlambientDataset(
            data_root=str(mock_dataset_dir),
            n_ambient=5,
            n_flash=3,
            image_size=(128, 128),
            augment=False,
            extract_masks=False,
        )
        
        if len(dataset) > 0:
            sample = dataset[0]
            
            assert sample['ambient_stack'].shape == (3 * 5, 128, 128)
            assert sample['flash_stack'].shape == (3 * 3, 128, 128)
            assert sample['target'].shape == (3, 128, 128)
    
    def test_dataset_with_masks(self, mock_dataset_dir):
        """Test dataset with mask extraction."""
        dataset = FlambientDataset(
            data_root=str(mock_dataset_dir),
            n_ambient=5,
            n_flash=3,
            image_size=(128, 128),
            augment=False,
            extract_masks=True,
        )
        
        if len(dataset) > 0:
            sample = dataset[0]
            
            assert 'window_mask' in sample
            assert 'shadow_mask' in sample
            assert sample['window_mask'].shape == (1, 128, 128)
            assert sample['shadow_mask'].shape == (1, 128, 128)
    
    def test_dataset_augmentation(self, mock_dataset_dir):
        """Test dataset augmentation."""
        dataset = FlambientDataset(
            data_root=str(mock_dataset_dir),
            n_ambient=5,
            n_flash=3,
            image_size=(128, 128),
            augment=True,
            extract_masks=False,
        )
        
        if len(dataset) > 0:
            sample1 = dataset[0]
            sample2 = dataset[0]  # Same index, but augmentation may differ
            
            # Shapes should be same
            assert sample1['ambient_stack'].shape == sample2['ambient_stack'].shape


class TestImageLoading:
    """Tests for image loading functions."""
    
    def test_load_16bit_png(self, temp_dir):
        """Test loading 16-bit PNG."""
        # Create test image
        img_array = np.random.rand(64, 64, 3).astype(np.float32)
        img_16bit = (img_array * 65535).astype(np.uint16)
        
        img_path = temp_dir / "test_16bit.png"
        
        # Use OpenCV to save 16-bit PNG (PIL has issues with 16-bit RGB)
        if HAS_CV2:
            img_bgr = cv2.cvtColor(img_16bit, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(img_path), img_bgr)
        elif HAS_PIL:
            # Fallback: save as 8-bit
            img_8bit = (img_array * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_8bit, mode='RGB')
            pil_img.save(str(img_path))
        else:
            pytest.skip("Need cv2 or PIL to save test images")
        
        # Load it
        loaded = load_16bit_png(str(img_path))
        
        assert loaded.shape == (64, 64, 3)
        assert loaded.dtype == np.float32
        assert (loaded >= 0).all()
        assert (loaded <= 1).all()

