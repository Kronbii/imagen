"""
Combined Loss module that aggregates all individual losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, Any

from .perceptual import PerceptualLoss, LPIPSLoss
from .window_loss import WindowWeightedLoss, AdaptiveWindowLoss
from .shadow_loss import ShadowLoss
from .gradient_loss import GradientLoss, SSIMLoss, MultiScaleSSIMLoss
from .color_stats_loss import ColorStatisticsLoss, ColorConsistencyLoss


class CombinedLoss(nn.Module):
    """
    Combined loss module that aggregates all losses for training.
    
    Loss components:
    1. L1 Reconstruction Loss
    2. Perceptual Loss (VGG16 or LPIPS)
    3. Window-weighted Loss
    4. Shadow Loss
    5. Edge/Gradient Loss (SSIM or gradient difference)
    6. Color Statistics Loss
    
    All weights are configurable.
    """
    
    def __init__(
        self,
        # Loss weights
        l1_weight: float = 1.0,
        perceptual_weight: float = 0.1,
        window_weight: float = 0.5,
        shadow_weight: float = 0.5,
        gradient_weight: float = 0.1,
        ssim_weight: float = 0.1,
        color_weight: float = 0.05,
        # Loss configurations
        use_lpips: bool = False,
        use_adaptive_window: bool = True,
        use_msssim: bool = False,
        # Threshold configs
        window_brightness_threshold: float = 0.7,
        shadow_darkness_threshold: float = 0.2,
    ):
        """
        Args:
            l1_weight: Weight for L1 reconstruction loss
            perceptual_weight: Weight for perceptual loss
            window_weight: Weight for window-weighted loss
            shadow_weight: Weight for shadow loss
            gradient_weight: Weight for gradient loss
            ssim_weight: Weight for SSIM loss
            color_weight: Weight for color statistics loss
            use_lpips: Use LPIPS instead of VGG perceptual
            use_adaptive_window: Use adaptive window loss
            use_msssim: Use multi-scale SSIM
            window_brightness_threshold: Threshold for window detection
            shadow_darkness_threshold: Threshold for shadow detection
        """
        super().__init__()
        
        # Store weights
        self.weights = {
            'l1': l1_weight,
            'perceptual': perceptual_weight,
            'window': window_weight,
            'shadow': shadow_weight,
            'gradient': gradient_weight,
            'ssim': ssim_weight,
            'color': color_weight,
        }
        
        # Initialize loss modules
        # 1. Perceptual loss
        if use_lpips:
            self.perceptual_loss = LPIPSLoss()
        else:
            self.perceptual_loss = PerceptualLoss()
        
        # 2. Window loss
        if use_adaptive_window:
            self.window_loss = AdaptiveWindowLoss(base_weight=2.0)
        else:
            self.window_loss = WindowWeightedLoss(
                weight=2.0,
                brightness_threshold=window_brightness_threshold,
            )
        
        # 3. Shadow loss
        self.shadow_loss = ShadowLoss(
            weight=2.0,
            darkness_threshold=shadow_darkness_threshold,
            use_soft_mask=True,
        )
        
        # 4. Gradient loss
        self.gradient_loss = GradientLoss(edge_weight=1.0)
        
        # 5. SSIM loss
        if use_msssim:
            self.ssim_loss = MultiScaleSSIMLoss()
        else:
            self.ssim_loss = SSIMLoss()
        
        # 6. Color statistics loss
        self.color_loss = ColorStatisticsLoss(
            mean_weight=1.0,
            std_weight=1.0,
            per_channel=True,
        )
    
    def update_weights(self, weight_dict: Dict[str, float]) -> None:
        """Update loss weights dynamically."""
        self.weights.update(weight_dict)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        ambient_input: torch.Tensor,
        base_linear: Optional[torch.Tensor] = None,
        window_mask: Optional[torch.Tensor] = None,
        shadow_mask: Optional[torch.Tensor] = None,
        return_components: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Compute combined loss.
        
        Args:
            pred: Final predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            ambient_input: Ambient stack for mask generation (B, 3*N, H, W)
            base_linear: Base linear output before tone mapping (optional)
            return_components: Return individual loss components
            
        Returns:
            total_loss: Scalar combined loss
            loss_dict: Dictionary with individual losses and masks
        """
        loss_dict = {}
        total_loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        
        # 1. L1 Reconstruction Loss
        l1 = F.l1_loss(pred, target)
        loss_dict['l1'] = l1
        total_loss = total_loss + self.weights['l1'] * l1
        
        # 2. Perceptual Loss
        if self.weights['perceptual'] > 0:
            perceptual = self.perceptual_loss(pred, target)
            loss_dict['perceptual'] = perceptual
            total_loss = total_loss + self.weights['perceptual'] * perceptual
        
        # 3. Window Loss
        if self.weights['window'] > 0:
            window, computed_window_mask = self.window_loss(
                pred, target, ambient_input, precomputed_mask=window_mask
            )
            loss_dict['window'] = window
            loss_dict['window_mask'] = computed_window_mask
            total_loss = total_loss + self.weights['window'] * window
        
        # 4. Shadow Loss
        if self.weights['shadow'] > 0:
            shadow, computed_shadow_mask = self.shadow_loss(
                pred, target, ambient_input, precomputed_mask=shadow_mask
            )
            loss_dict['shadow'] = shadow
            loss_dict['shadow_mask'] = computed_shadow_mask
            total_loss = total_loss + self.weights['shadow'] * shadow
        
        # 5. Gradient Loss
        if self.weights['gradient'] > 0:
            gradient = self.gradient_loss(pred, target)
            loss_dict['gradient'] = gradient
            total_loss = total_loss + self.weights['gradient'] * gradient
        
        # 6. SSIM Loss
        if self.weights['ssim'] > 0:
            ssim = self.ssim_loss(pred, target)
            loss_dict['ssim'] = ssim
            total_loss = total_loss + self.weights['ssim'] * ssim
        
        # 7. Color Statistics Loss
        if self.weights['color'] > 0:
            color, color_stats = self.color_loss(pred, target)
            loss_dict['color'] = color
            loss_dict['color_stats'] = color_stats
            total_loss = total_loss + self.weights['color'] * color
        
        # Optional: Base linear loss (helps stabilize training)
        if base_linear is not None:
            base_l1 = F.l1_loss(base_linear, target)
            loss_dict['base_l1'] = base_l1
            total_loss = total_loss + 0.1 * base_l1
        
        loss_dict['total'] = total_loss
        loss_dict['weights'] = self.weights
        
        return total_loss, loss_dict


class ScheduledLoss(nn.Module):
    """
    Loss with scheduled weight ramping.
    Useful for curriculum learning.
    """
    
    def __init__(
        self,
        base_loss: CombinedLoss,
        warmup_steps: int = 1000,
        schedule: Optional[Dict[str, Tuple[float, float]]] = None,
    ):
        """
        Args:
            base_loss: The base combined loss module
            warmup_steps: Number of warmup steps
            schedule: Dict mapping loss name to (start_weight, end_weight)
        """
        super().__init__()
        
        self.base_loss = base_loss
        self.warmup_steps = warmup_steps
        
        # Default schedule: start with just L1, gradually add others
        if schedule is None:
            schedule = {
                'l1': (1.0, 1.0),
                'perceptual': (0.0, 0.1),
                'window': (0.0, 0.5),
                'shadow': (0.0, 0.5),
                'gradient': (0.0, 0.1),
                'ssim': (0.0, 0.1),
                'color': (0.0, 0.05),
            }
        
        self.schedule = schedule
        self.current_step = 0
    
    def _get_scheduled_weights(self) -> Dict[str, float]:
        """Get current weights based on schedule."""
        if self.current_step >= self.warmup_steps:
            progress = 1.0
        else:
            progress = self.current_step / self.warmup_steps
        
        weights = {}
        for name, (start, end) in self.schedule.items():
            weights[name] = start + progress * (end - start)
        
        return weights
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        ambient_input: torch.Tensor,
        base_linear: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Compute loss with scheduled weights."""
        
        # Update weights
        scheduled_weights = self._get_scheduled_weights()
        self.base_loss.update_weights(scheduled_weights)
        
        # Compute loss
        loss, loss_dict = self.base_loss(
            pred, target, ambient_input, base_linear
        )
        
        loss_dict['step'] = self.current_step
        loss_dict['scheduled_weights'] = scheduled_weights
        
        return loss, loss_dict
    
    def step(self) -> None:
        """Increment step counter."""
        self.current_step += 1


def create_loss_function(config: Dict[str, Any]) -> CombinedLoss:
    """
    Factory function to create loss from config.
    
    Args:
        config: Dictionary with loss configuration
        
    Returns:
        Configured CombinedLoss instance
    """
    default_config = {
        'l1_weight': 1.0,
        'perceptual_weight': 0.1,
        'window_weight': 0.5,
        'shadow_weight': 0.5,
        'gradient_weight': 0.1,
        'ssim_weight': 0.1,
        'color_weight': 0.05,
        'use_lpips': False,
        'use_adaptive_window': True,
        'use_msssim': False,
        'window_brightness_threshold': 0.7,
        'shadow_darkness_threshold': 0.2,
    }
    
    default_config.update(config)
    
    return CombinedLoss(**default_config)

