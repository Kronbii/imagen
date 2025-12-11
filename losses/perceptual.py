"""
Perceptual Loss using VGG16 or LPIPS.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import List, Optional
import os
from pathlib import Path


class VGG16Features(nn.Module):
    """
    VGG16 feature extractor for perceptual loss.
    Extracts features from multiple layers.
    """
    
    def __init__(
        self,
        layers: List[str] = None,
        normalize_input: bool = True,
    ):
        super().__init__()
        
        # Default layers for perceptual loss
        if layers is None:
            layers = ['relu1_2', 'relu2_2', 'relu3_3', 'relu4_3']
        
        self.layers = layers
        self.normalize_input = normalize_input
        
        # Load pretrained VGG16 - use cached weights if available
        vgg16_weights_path = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "vgg16-397923af.pth"
        
        if vgg16_weights_path.exists():
            # Load from cached weights file directly (faster, no network check)
            vgg = models.vgg16(weights=None)  # Don't load weights yet
            state_dict = torch.load(vgg16_weights_path, map_location='cpu', weights_only=True)
            vgg.load_state_dict(state_dict)
        else:
            # Fallback to standard loading (will download if needed)
            vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        
        # Layer name to index mapping
        self.layer_map = {
            'relu1_1': 1, 'relu1_2': 3,
            'relu2_1': 6, 'relu2_2': 8,
            'relu3_1': 11, 'relu3_2': 13, 'relu3_3': 15,
            'relu4_1': 18, 'relu4_2': 20, 'relu4_3': 22,
            'relu5_1': 25, 'relu5_2': 27, 'relu5_3': 29,
        }
        
        # Get max layer index
        max_idx = max(self.layer_map[l] for l in layers) + 1
        
        # Extract features up to max layer
        self.features = nn.Sequential(*list(vgg.features.children())[:max_idx])
        
        # Freeze weights
        for param in self.parameters():
            param.requires_grad = False
        
        # ImageNet normalization
        self.register_buffer(
            'mean',
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'std',
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract multi-layer features.
        
        Args:
            x: Input tensor (B, 3, H, W) in range [0, 1]
            
        Returns:
            List of feature tensors at specified layers
        """
        # Normalize input
        if self.normalize_input:
            x = (x - self.mean) / self.std
        
        # Extract features
        features = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            # Check if current layer is in our list
            for name, idx in self.layer_map.items():
                if i == idx and name in self.layers:
                    features.append(x)
        
        return features


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG16 features.
    
    L_perc = sum_l ||phi_l(pred) - phi_l(target)||_1
    """
    
    def __init__(
        self,
        layers: List[str] = None,
        weights: List[float] = None,
        normalize_input: bool = True,
    ):
        super().__init__()
        
        if layers is None:
            layers = ['relu1_2', 'relu2_2', 'relu3_3', 'relu4_3']
        
        if weights is None:
            weights = [1.0] * len(layers)
        
        assert len(weights) == len(layers)
        
        self.layers = layers
        self.weights = weights
        
        self.vgg = VGG16Features(layers=layers, normalize_input=normalize_input)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute perceptual loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            
        Returns:
            Scalar perceptual loss
        """
        # Clamp to valid range
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)
        
        # Extract features
        pred_features = self.vgg(pred)
        target_features = self.vgg(target)
        
        # Compute weighted L1 loss at each layer
        loss = 0.0
        for w, pred_f, target_f in zip(self.weights, pred_features, target_features):
            loss = loss + w * F.l1_loss(pred_f, target_f)
        
        return loss


class LPIPSLoss(nn.Module):
    """
    LPIPS (Learned Perceptual Image Patch Similarity) loss.
    Uses pretrained VGG with learned linear weights.
    """
    
    def __init__(
        self,
        net: str = 'vgg',
        spatial: bool = False,
    ):
        super().__init__()
        
        self.net = net
        self.spatial = spatial
        
        # Try to import LPIPS
        try:
            import lpips
            self.lpips_net = lpips.LPIPS(net=net, spatial=spatial)
            # Freeze
            for param in self.lpips_net.parameters():
                param.requires_grad = False
            self.use_lpips = True
        except ImportError:
            # Fallback to VGG perceptual loss
            print("LPIPS not installed, using VGG perceptual loss instead")
            self.perceptual = PerceptualLoss()
            self.use_lpips = False
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute LPIPS loss.
        
        Args:
            pred: Predicted image (B, 3, H, W) in range [0, 1]
            target: Target image (B, 3, H, W) in range [0, 1]
            
        Returns:
            Scalar LPIPS loss
        """
        if self.use_lpips:
            # LPIPS expects [-1, 1] range
            pred_scaled = 2 * torch.clamp(pred, 0, 1) - 1
            target_scaled = 2 * torch.clamp(target, 0, 1) - 1
            
            loss = self.lpips_net(pred_scaled, target_scaled)
            
            if self.spatial:
                return loss
            return loss.mean()
        else:
            return self.perceptual(pred, target)

