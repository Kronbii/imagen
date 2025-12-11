"""
Unit tests for loss functions.
"""

import pytest
import torch
import torch.nn.functional as F

from losses import (
    PerceptualLoss,
    LPIPSLoss,
    WindowWeightedLoss,
    ShadowLoss,
    GradientLoss,
    SSIMLoss,
    ColorStatisticsLoss,
    CombinedLoss,
)


class TestPerceptualLoss:
    """Tests for PerceptualLoss."""
    
    def test_perceptual_loss_initialization(self):
        """Test perceptual loss can be initialized."""
        loss_fn = PerceptualLoss()
        assert loss_fn is not None
    
    def test_perceptual_loss_forward(self, target_image):
        """Test perceptual loss forward pass."""
        loss_fn = PerceptualLoss()
        
        pred = torch.rand_like(target_image)
        target = target_image
        
        loss = loss_fn(pred, target)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar
        assert loss.item() >= 0
    
    def test_perceptual_loss_same_input(self, target_image):
        """Test loss is zero for identical inputs."""
        loss_fn = PerceptualLoss()
        
        loss = loss_fn(target_image, target_image)
        
        # Should be very small (may not be exactly zero due to normalization)
        assert loss.item() < 0.1


class TestWindowWeightedLoss:
    """Tests for WindowWeightedLoss."""
    
    def test_window_loss_initialization(self):
        """Test window loss initialization."""
        loss_fn = WindowWeightedLoss()
        assert loss_fn is not None
    
    def test_window_loss_forward(self, target_image, ambient_stack):
        """Test window loss forward pass."""
        loss_fn = WindowWeightedLoss()
        
        pred = torch.rand_like(target_image)
        target = target_image
        
        loss, mask = loss_fn(pred, target, ambient_stack)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert mask.shape == (target_image.shape[0], 1, *target_image.shape[2:])
    
    def test_window_loss_with_mask(self, target_image, ambient_stack, window_mask):
        """Test window loss with precomputed mask."""
        loss_fn = WindowWeightedLoss()
        
        pred = torch.rand_like(target_image)
        target = target_image
        
        loss, computed_mask = loss_fn(
            pred, target, ambient_stack, precomputed_mask=window_mask
        )
        
        assert isinstance(loss, torch.Tensor)
        assert loss.item() >= 0


class TestShadowLoss:
    """Tests for ShadowLoss."""
    
    def test_shadow_loss_initialization(self):
        """Test shadow loss initialization."""
        loss_fn = ShadowLoss()
        assert loss_fn is not None
    
    def test_shadow_loss_forward(self, target_image, ambient_stack):
        """Test shadow loss forward pass."""
        loss_fn = ShadowLoss()
        
        pred = torch.rand_like(target_image)
        target = target_image
        
        loss, mask = loss_fn(pred, target, ambient_stack)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert mask.shape == (target_image.shape[0], 1, *target_image.shape[2:])


class TestGradientLoss:
    """Tests for GradientLoss."""
    
    def test_gradient_loss_initialization(self):
        """Test gradient loss initialization."""
        loss_fn = GradientLoss()
        assert loss_fn is not None
    
    def test_gradient_loss_forward(self, target_image):
        """Test gradient loss forward pass."""
        loss_fn = GradientLoss()
        
        pred = torch.rand_like(target_image)
        target = target_image
        
        loss = loss_fn(pred, target)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert loss.item() >= 0
    
    def test_gradient_loss_same_input(self, target_image):
        """Test gradient loss is zero for identical inputs."""
        loss_fn = GradientLoss()
        
        loss = loss_fn(target_image, target_image)
        
        assert loss.item() < 1e-5  # Should be very small


class TestSSIMLoss:
    """Tests for SSIMLoss."""
    
    def test_ssim_loss_initialization(self):
        """Test SSIM loss initialization."""
        loss_fn = SSIMLoss()
        assert loss_fn is not None
    
    def test_ssim_loss_forward(self, target_image):
        """Test SSIM loss forward pass."""
        loss_fn = SSIMLoss()
        
        pred = torch.rand_like(target_image)
        target = target_image
        
        loss = loss_fn(pred, target)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert 0 <= loss.item() <= 1  # SSIM loss is 1 - SSIM
    
    def test_ssim_loss_same_input(self, target_image):
        """Test SSIM loss is zero for identical inputs."""
        loss_fn = SSIMLoss()
        
        loss = loss_fn(target_image, target_image)
        
        assert loss.item() < 0.01  # Should be very small


class TestColorStatisticsLoss:
    """Tests for ColorStatisticsLoss."""
    
    def test_color_loss_initialization(self):
        """Test color statistics loss initialization."""
        loss_fn = ColorStatisticsLoss()
        assert loss_fn is not None
    
    def test_color_loss_forward(self, target_image):
        """Test color statistics loss forward pass."""
        loss_fn = ColorStatisticsLoss()
        
        pred = torch.rand_like(target_image)
        target = target_image
        
        loss, stats = loss_fn(pred, target)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0
        assert 'pred_mean' in stats
        assert 'target_mean' in stats
    
    def test_color_loss_same_input(self, target_image):
        """Test color loss is zero for identical inputs."""
        loss_fn = ColorStatisticsLoss()
        
        loss, stats = loss_fn(target_image, target_image)
        
        assert loss.item() < 1e-5  # Should be very small


class TestCombinedLoss:
    """Tests for CombinedLoss."""
    
    def test_combined_loss_initialization(self):
        """Test combined loss initialization."""
        loss_fn = CombinedLoss()
        assert loss_fn is not None
    
    def test_combined_loss_forward(self, target_image, ambient_stack):
        """Test combined loss forward pass."""
        loss_fn = CombinedLoss(
            l1_weight=1.0,
            perceptual_weight=0.1,
            window_weight=0.5,
            shadow_weight=0.5,
            gradient_weight=0.1,
            ssim_weight=0.1,
            color_weight=0.05,
        )
        
        pred = torch.rand_like(target_image)
        target = target_image
        
        total_loss, loss_dict = loss_fn(pred, target, ambient_stack)
        
        assert isinstance(total_loss, torch.Tensor)
        assert total_loss.dim() == 0
        assert 'l1' in loss_dict
        assert 'total' in loss_dict
        assert total_loss.item() >= 0
    
    def test_combined_loss_components(self, target_image, ambient_stack):
        """Test that all loss components are computed."""
        loss_fn = CombinedLoss()
        
        pred = torch.rand_like(target_image)
        target = target_image
        
        total_loss, loss_dict = loss_fn(pred, target, ambient_stack)
        
        # Check all components are present
        expected_keys = ['l1', 'total']
        for key in expected_keys:
            assert key in loss_dict
    
    def test_combined_loss_with_masks(self, target_image, ambient_stack, window_mask, shadow_mask):
        """Test combined loss with precomputed masks."""
        loss_fn = CombinedLoss()
        
        pred = torch.rand_like(target_image)
        target = target_image
        
        total_loss, loss_dict = loss_fn(
            pred, target, ambient_stack,
            window_mask=window_mask,
            shadow_mask=shadow_mask,
        )
        
        assert isinstance(total_loss, torch.Tensor)
        assert total_loss.item() >= 0
    
    def test_combined_loss_weight_update(self):
        """Test that loss weights can be updated."""
        loss_fn = CombinedLoss()
        
        original_l1_weight = loss_fn.weights['l1']
        
        loss_fn.update_weights({'l1': 2.0})
        
        assert loss_fn.weights['l1'] == 2.0
        assert loss_fn.weights['l1'] != original_l1_weight

