"""
Unit tests for training utilities.
"""

import pytest
import warnings
import torch
from pathlib import Path
import tempfile
import shutil

# Suppress expected warnings:
# 1. VGG16 deprecation warnings from torchvision (not actionable - we use recommended API)
# 2. torch.load warning - we need weights_only=False for checkpoints containing optimizer states
#    This warning is informational about future PyTorch versions, but False is correct for our use case
warnings.filterwarnings("ignore", category=UserWarning, message=".*pretrained.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*weight enum.*")
# Note: torch.load warning is expected - we need weights_only=False for checkpoints with optimizer states

from train.trainer import FlambientTrainer, compute_psnr
from model import FlambientFusionModel
from losses import CombinedLoss


class TestPSNR:
    """Tests for PSNR computation."""
    
    def test_psnr_identical(self, target_image):
        """Test PSNR is infinite for identical images."""
        psnr = compute_psnr(target_image, target_image)
        assert psnr == float('inf')
    
    def test_psnr_different(self, target_image):
        """Test PSNR computation for different images."""
        pred = torch.rand_like(target_image)
        psnr = compute_psnr(pred, target_image)
        
        assert isinstance(psnr, float)
        assert psnr >= 0
        assert psnr != float('inf')


class TestFlambientTrainer:
    """Tests for FlambientTrainer."""
    
    def test_trainer_initialization(self, model_config, ambient_stack, flash_stack, target_image):
        """Test trainer can be initialized."""
        from torch.utils.data import TensorDataset, DataLoader
        
        model = FlambientFusionModel(**model_config)
        loss_fn = CombinedLoss()
        
        # Create minimal dataset
        dataset = TensorDataset(
            ambient_stack, flash_stack, target_image,
            torch.ones(ambient_stack.shape[0]),  # flash_available
            torch.ones(ambient_stack.shape[0]),   # lights_on
        )
        
        def collate_fn(batch):
            ambient, flash, target, flash_avail, lights = zip(*batch)
            return {
                'ambient_stack': torch.stack(ambient),
                'flash_stack': torch.stack(flash),
                'target': torch.stack(target),
                'flash_available': torch.stack(flash_avail),
                'lights_on': torch.stack(lights),
            }
        
        train_loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)
        
        trainer = FlambientTrainer(
            model=model,
            loss_fn=loss_fn,
            train_loader=train_loader,
            val_loader=None,
            num_epochs=1,
            use_amp=False,  # Disable AMP for testing
            device='cpu',
        )
        
        assert trainer.model is not None
        assert trainer.loss_fn is not None
    
    def test_trainer_checkpoint_save_load(self, model_config, ambient_stack, flash_stack, target_image, temp_dir):
        """Test checkpoint saving and loading."""
        from torch.utils.data import TensorDataset, DataLoader
        
        model = FlambientFusionModel(**model_config)
        loss_fn = CombinedLoss()
        
        dataset = TensorDataset(
            ambient_stack, flash_stack, target_image,
            torch.ones(ambient_stack.shape[0]),
            torch.ones(ambient_stack.shape[0]),
        )
        
        def collate_fn(batch):
            ambient, flash, target, flash_avail, lights = zip(*batch)
            return {
                'ambient_stack': torch.stack(ambient),
                'flash_stack': torch.stack(flash),
                'target': torch.stack(target),
                'flash_available': torch.stack(flash_avail),
                'lights_on': torch.stack(lights),
            }
        
        train_loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)
        
        trainer = FlambientTrainer(
            model=model,
            loss_fn=loss_fn,
            train_loader=train_loader,
            checkpoint_dir=str(temp_dir),
            device='cpu',
            use_amp=False,
        )
        
        # Save checkpoint
        trainer.save_checkpoint('test_checkpoint.pt')
        
        assert (temp_dir / 'test_checkpoint.pt').exists()
        
        # Create new trainer and load
        model2 = FlambientFusionModel(**model_config)
        trainer2 = FlambientTrainer(
            model=model2,
            loss_fn=loss_fn,
            train_loader=train_loader,
            checkpoint_dir=str(temp_dir),
            device='cpu',
            use_amp=False,
        )
        
        trainer2.load_checkpoint(str(temp_dir / 'test_checkpoint.pt'))
        
        assert trainer2.current_epoch == trainer.current_epoch

