"""
Unit tests for inference processor.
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

from inference.processor import FlambientInferenceProcessor, load_16bit_image
from model import FlambientFusionModel


@pytest.fixture
def inference_model(model_config):
    """Create a model for inference testing."""
    model = FlambientFusionModel(**model_config)
    model.eval()
    return model


@pytest.fixture
def inference_processor(inference_model, small_device):
    """Create inference processor."""
    config = {
        'model': {
            'n_ambient': 5,
            'n_flash': 3,
        }
    }
    return FlambientInferenceProcessor(inference_model, small_device, config)


@pytest.fixture
def mock_input_dir(temp_dir):
    """Create mock input directory with exposure images."""
    # Create ambient images (16-bit PNGs)
    for i, ev in enumerate([-1.5, -1.0, 0.0, 1.0, 1.5]):
        img = np.random.rand(128, 128, 3).astype(np.float32)
        img_16bit = (img * 65535).astype(np.uint16)
        
        # Use OpenCV to save 16-bit PNGs (PIL has issues with 16-bit RGB)
        if HAS_CV2:
            img_bgr = cv2.cvtColor(img_16bit, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(temp_dir / f"ev{ev}.png"), img_bgr)
        elif HAS_PIL:
            # Fallback: save as 8-bit if cv2 not available
            img_8bit = (img * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_8bit, mode='RGB')
            pil_img.save(temp_dir / f"ev{ev}.png")
        else:
            raise ImportError("Need cv2 or PIL to save test images")
    
    # Create flash images
    for i in range(3):
        img = np.random.rand(128, 128, 3).astype(np.float32)
        img_16bit = (img * 65535).astype(np.uint16)
        
        if HAS_CV2:
            img_bgr = cv2.cvtColor(img_16bit, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(temp_dir / f"flash_{i:02d}.png"), img_bgr)
        elif HAS_PIL:
            img_8bit = (img * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_8bit, mode='RGB')
            pil_img.save(temp_dir / f"flash_{i:02d}.png")
        else:
            raise ImportError("Need cv2 or PIL to save test images")
    
    return temp_dir


class TestImageLoading:
    """Tests for image loading in inference."""
    
    def test_load_16bit_image(self, temp_dir):
        """Test loading 16-bit image."""
        # Create test image
        img_array = np.random.rand(64, 64, 3).astype(np.float32)
        img_16bit = (img_array * 65535).astype(np.uint16)
        
        img_path = temp_dir / "test.png"
        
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
        
        loaded = load_16bit_image(str(img_path))
        
        assert loaded.shape == (64, 64, 3)
        assert loaded.dtype == np.float32
        assert (loaded >= 0).all()
        assert (loaded <= 1).all()


class TestFlambientInferenceProcessor:
    """Tests for FlambientInferenceProcessor."""
    
    def test_processor_initialization(self, inference_processor):
        """Test processor can be initialized."""
        assert inference_processor is not None
        assert inference_processor.model is not None
    
    def test_load_exposure_stack(self, inference_processor, mock_input_dir):
        """Test loading exposure stack."""
        ambient, flash, metadata = inference_processor.load_exposure_stack(
            str(mock_input_dir)
        )
        
        assert ambient.dim() == 3  # (3*N, H, W)
        assert flash.dim() == 3
        assert 'n_ambient_loaded' in metadata
        assert 'n_flash_loaded' in metadata
        assert 'flash_available' in metadata
    
    def test_load_exposure_stack_no_flash(self, inference_processor, temp_dir):
        """Test loading exposure stack with no flash."""
        # Create only ambient images
        for i, ev in enumerate([-1.0, 0.0, 1.0]):
            img = np.random.rand(128, 128, 3).astype(np.float32)
            img_16bit = (img * 65535).astype(np.uint16)
            
            # Use OpenCV to save 16-bit PNGs
            if HAS_CV2:
                img_bgr = cv2.cvtColor(img_16bit, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(temp_dir / f"ev{ev}.png"), img_bgr)
            elif HAS_PIL:
                img_8bit = (img * 255).astype(np.uint8)
                pil_img = Image.fromarray(img_8bit, mode='RGB')
                pil_img.save(temp_dir / f"ev{ev}.png")
            else:
                pytest.skip("Need cv2 or PIL to save test images")
        
        ambient, flash, metadata = inference_processor.load_exposure_stack(
            str(temp_dir)
        )
        
        assert ambient.dim() == 3
        assert flash.dim() == 3
        assert metadata['flash_available'] == False
        assert torch.all(flash == 0)
    
    def test_run_model(self, inference_processor, image_size):
        """Test running model inference."""
        H, W = image_size
        
        ambient = torch.randn(3 * 5, H, W)
        flash = torch.randn(3 * 3, H, W)
        
        final, base_linear, tone_map = inference_processor.run_model(
            ambient, flash, flash_available=True
        )
        
        assert final.shape == (3, H, W)
        assert base_linear.shape == (3, H, W)
        assert 'a' in tone_map
        assert 'b' in tone_map
    
    def test_run_model_no_flash(self, inference_processor, image_size):
        """Test running model with no flash."""
        H, W = image_size
        
        ambient = torch.randn(3 * 5, H, W)
        flash = None
        
        final, base_linear, tone_map = inference_processor.run_model(
            ambient, flash, flash_available=False
        )
        
        assert final.shape == (3, H, W)
        assert (final >= 0).all()
    
    def test_postprocess_and_save(self, inference_processor, temp_dir, image_size):
        """Test postprocessing and saving."""
        H, W = image_size
        
        final_output = torch.rand(3, H, W)
        base_output = torch.rand(3, H, W)
        tone_map = {
            'a': torch.rand(3, H, W),
            'b': torch.rand(3, H, W),
        }
        
        output_dir = temp_dir / "output"
        inference_processor.postprocess_and_save(
            final_output, str(output_dir), base_output, tone_map
        )
        
        # Check files were created
        assert (output_dir / "final_16bit.png").exists()
        assert (output_dir / "final_preview_srgb.png").exists()
        assert (output_dir / "base_linear_16bit.png").exists()
        assert (output_dir / "tone_map.npy").exists()
    
    def test_process_folder(self, inference_processor, mock_input_dir, temp_dir):
        """Test complete folder processing."""
        output_dir = temp_dir / "output"
        
        result = inference_processor.process_folder(
            str(mock_input_dir),
            str(output_dir)
        )
        
        assert result['success'] == True
        assert 'n_ambient_loaded' in result
        assert 'n_flash_loaded' in result
        assert (output_dir / "final_16bit.png").exists()
        assert (output_dir / "final_preview_srgb.png").exists()

