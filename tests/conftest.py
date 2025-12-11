"""
Pytest configuration and shared fixtures.
"""

import pytest
import torch
import numpy as np
from pathlib import Path
import tempfile
import shutil

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def device():
    """Get available device for testing."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@pytest.fixture
def small_device():
    """Force CPU for small tests."""
    return torch.device('cpu')


@pytest.fixture
def batch_size():
    """Default batch size for tests."""
    return 2


@pytest.fixture
def image_size():
    """Default image size for tests (small for speed)."""
    return (128, 128)  # (H, W)


@pytest.fixture
def n_ambient():
    """Number of ambient exposures."""
    return 5


@pytest.fixture
def n_flash():
    """Number of flash exposures."""
    return 3


@pytest.fixture
def ambient_stack(batch_size, n_ambient, image_size):
    """Create dummy ambient stack tensor."""
    H, W = image_size
    return torch.randn(batch_size, 3 * n_ambient, H, W)


@pytest.fixture
def flash_stack(batch_size, n_flash, image_size):
    """Create dummy flash stack tensor."""
    H, W = image_size
    return torch.randn(batch_size, 3 * n_flash, H, W)


@pytest.fixture
def target_image(batch_size, image_size):
    """Create dummy target image."""
    H, W = image_size
    return torch.rand(batch_size, 3, H, W)


@pytest.fixture
def model_config(n_ambient, n_flash):
    """Model configuration for tests."""
    return {
        'n_ambient': n_ambient,
        'n_flash': n_flash,
        'base_channels': 32,  # Small for speed
        'num_levels': 3,      # Reduced levels
        'embedding_dim': 128, # Smaller embedding
        'tone_grid': 8,       # Smaller grid
        'use_residual_decoder': False,  # Simpler decoder
        'use_multiscale_hdr': False,
        'use_cross_attention_fusion': False,  # Simpler fusion
    }


@pytest.fixture
def temp_dir():
    """Create temporary directory for file I/O tests."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_image_array(image_size):
    """Create sample image array."""
    H, W = image_size
    return np.random.rand(H, W, 3).astype(np.float32)


@pytest.fixture
def window_mask(batch_size, image_size):
    """Create dummy window mask."""
    H, W = image_size
    mask = torch.zeros(batch_size, 1, H, W)
    # Create some bright regions
    mask[:, :, H//4:3*H//4, W//4:3*W//4] = 1.0
    return mask


@pytest.fixture
def shadow_mask(batch_size, image_size):
    """Create dummy shadow mask."""
    H, W = image_size
    mask = torch.zeros(batch_size, 1, H, W)
    # Create some dark regions
    mask[:, :, :H//2, :W//2] = 1.0
    return mask


@pytest.fixture
def flash_available(batch_size):
    """Flash availability flag."""
    return torch.ones(batch_size, dtype=torch.float32)


@pytest.fixture
def no_flash_available(batch_size):
    """No flash flag."""
    return torch.zeros(batch_size, dtype=torch.float32)

