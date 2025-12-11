"""
Gradient / Edge Loss and SSIM Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class GradientLoss(nn.Module):
    """
    Gradient difference loss for edge preservation.
    Computes L1 loss on image gradients (Sobel operator).
    """
    
    def __init__(
        self,
        edge_weight: float = 1.0,
        use_sobel: bool = True,
    ):
        """
        Args:
            edge_weight: Weight for gradient loss
            use_sobel: Use Sobel operator (vs simple differences)
        """
        super().__init__()
        
        self.edge_weight = edge_weight
        self.use_sobel = use_sobel
        
        if use_sobel:
            # Sobel kernels
            sobel_x = torch.tensor([
                [-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1]
            ], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 4.0
            
            sobel_y = torch.tensor([
                [-1, -2, -1],
                [0, 0, 0],
                [1, 2, 1]
            ], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 4.0
            
            self.register_buffer('sobel_x', sobel_x)
            self.register_buffer('sobel_y', sobel_y)
    
    def _compute_gradients(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute image gradients.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            grad_x, grad_y: Gradient tensors
        """
        if self.use_sobel:
            # Apply Sobel per channel
            B, C, H, W = x.shape
            
            # Reshape for grouped conv
            x_flat = x.view(B * C, 1, H, W)
            
            grad_x = F.conv2d(x_flat, self.sobel_x, padding=1)
            grad_y = F.conv2d(x_flat, self.sobel_y, padding=1)
            
            grad_x = grad_x.view(B, C, H, W)
            grad_y = grad_y.view(B, C, H, W)
        else:
            # Simple differences
            grad_x = x[:, :, :, 1:] - x[:, :, :, :-1]
            grad_y = x[:, :, 1:, :] - x[:, :, :-1, :]
            
            # Pad to same size
            grad_x = F.pad(grad_x, (0, 1, 0, 0))
            grad_y = F.pad(grad_y, (0, 0, 0, 1))
        
        return grad_x, grad_y
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute gradient loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            
        Returns:
            Scalar gradient loss
        """
        # Compute gradients
        pred_gx, pred_gy = self._compute_gradients(pred)
        target_gx, target_gy = self._compute_gradients(target)
        
        # L1 loss on gradients
        loss_x = F.l1_loss(pred_gx, target_gx)
        loss_y = F.l1_loss(pred_gy, target_gy)
        
        return self.edge_weight * (loss_x + loss_y)


class SSIMLoss(nn.Module):
    """
    Structural Similarity Index (SSIM) loss.
    SSIM measures structural similarity between images.
    Loss = 1 - SSIM (so minimizing loss maximizes SSIM)
    """
    
    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        channels: int = 3,
        size_average: bool = True,
    ):
        """
        Args:
            window_size: Size of Gaussian window
            sigma: Standard deviation of Gaussian
            channels: Number of image channels
            size_average: Average over batch and spatial dimensions
        """
        super().__init__()
        
        self.window_size = window_size
        self.sigma = sigma
        self.channels = channels
        self.size_average = size_average
        
        # Create Gaussian window
        window = self._create_gaussian_window(window_size, sigma)
        self.register_buffer('window', window.expand(channels, 1, window_size, window_size))
        
        # SSIM constants
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2
    
    def _create_gaussian_window(
        self,
        window_size: int,
        sigma: float,
    ) -> torch.Tensor:
        """Create 2D Gaussian window."""
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        
        window = g.unsqueeze(1) @ g.unsqueeze(0)
        return window.unsqueeze(0).unsqueeze(0)
    
    def _compute_ssim(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute SSIM between two images.
        
        Returns:
            ssim_map: Per-pixel SSIM values
            cs_map: Contrast-structure component
        """
        # Ensure window is on correct device
        window = self.window.to(img1.device)
        
        # Compute means
        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=self.channels)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=self.channels)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        # Compute variances and covariance
        sigma1_sq = F.conv2d(
            img1 ** 2, window, padding=self.window_size // 2, groups=self.channels
        ) - mu1_sq
        sigma2_sq = F.conv2d(
            img2 ** 2, window, padding=self.window_size // 2, groups=self.channels
        ) - mu2_sq
        sigma12 = F.conv2d(
            img1 * img2, window, padding=self.window_size // 2, groups=self.channels
        ) - mu1_mu2
        
        # SSIM formula
        ssim_num = (2 * mu1_mu2 + self.C1) * (2 * sigma12 + self.C2)
        ssim_den = (mu1_sq + mu2_sq + self.C1) * (sigma1_sq + sigma2_sq + self.C2)
        ssim_map = ssim_num / ssim_den
        
        # Contrast-structure (for MS-SSIM)
        cs_map = (2 * sigma12 + self.C2) / (sigma1_sq + sigma2_sq + self.C2)
        
        return ssim_map, cs_map
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute SSIM loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            
        Returns:
            SSIM loss (1 - SSIM)
        """
        # Clamp to valid range
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)
        
        ssim_map, _ = self._compute_ssim(pred, target)
        
        if self.size_average:
            return 1 - ssim_map.mean()
        else:
            return 1 - ssim_map.mean(dim=(1, 2, 3))


class MultiScaleSSIMLoss(nn.Module):
    """
    Multi-Scale SSIM (MS-SSIM) loss.
    Computes SSIM at multiple scales for better quality assessment.
    """
    
    def __init__(
        self,
        window_size: int = 11,
        channels: int = 3,
        weights: Optional[Tuple[float, ...]] = None,
    ):
        """
        Args:
            window_size: Size of Gaussian window
            channels: Number of image channels
            weights: Weights for each scale (default: 5 scales)
        """
        super().__init__()
        
        self.window_size = window_size
        self.channels = channels
        
        # Default weights from MS-SSIM paper
        if weights is None:
            weights = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
        self.weights = weights
        self.num_scales = len(weights)
        
        # Create SSIM module for computing at each scale
        self.ssim = SSIMLoss(
            window_size=window_size,
            channels=channels,
            size_average=False,
        )
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MS-SSIM loss."""
        
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)
        
        mcs_list = []
        ssim_val = None
        
        for i in range(self.num_scales):
            ssim_map, cs_map = self.ssim._compute_ssim(pred, target)
            
            if i < self.num_scales - 1:
                mcs_list.append(cs_map.mean(dim=(1, 2, 3)))
                # Downsample
                pred = F.avg_pool2d(pred, kernel_size=2)
                target = F.avg_pool2d(target, kernel_size=2)
            else:
                ssim_val = ssim_map.mean(dim=(1, 2, 3))
        
        # Combine scales
        mcs_stack = torch.stack(mcs_list, dim=1)  # (B, num_scales-1)
        
        # Apply weights
        weights = torch.tensor(
            self.weights[:-1], device=pred.device, dtype=pred.dtype
        )
        
        ms_ssim = (mcs_stack ** weights).prod(dim=1) * (ssim_val ** self.weights[-1])
        
        return 1 - ms_ssim.mean()


class EdgeAwareGradientLoss(nn.Module):
    """
    Edge-aware gradient loss that focuses on significant edges.
    Reduces penalty on smooth gradients while preserving sharp edges.
    """
    
    def __init__(
        self,
        edge_threshold: float = 0.1,
        weight: float = 1.0,
    ):
        super().__init__()
        
        self.edge_threshold = edge_threshold
        self.weight = weight
        
        # Sobel kernels
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 4.0
        
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 4.0
        
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Compute edge-aware gradient loss."""
        
        B, C, H, W = pred.shape
        
        # Convert to grayscale for edge detection
        weights = torch.tensor([0.2126, 0.7152, 0.0722], device=pred.device)
        target_gray = (target * weights.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        
        # Detect edges in target
        target_gx = F.conv2d(target_gray, self.sobel_x, padding=1)
        target_gy = F.conv2d(target_gray, self.sobel_y, padding=1)
        target_edges = torch.sqrt(target_gx ** 2 + target_gy ** 2 + 1e-8)
        
        # Edge mask (focus on significant edges)
        edge_mask = (target_edges > self.edge_threshold).float()
        
        # Compute gradients for pred
        pred_flat = pred.view(B * C, 1, H, W)
        target_flat = target.view(B * C, 1, H, W)
        
        pred_gx = F.conv2d(pred_flat, self.sobel_x, padding=1).view(B, C, H, W)
        pred_gy = F.conv2d(pred_flat, self.sobel_y, padding=1).view(B, C, H, W)
        target_gx_c = F.conv2d(target_flat, self.sobel_x, padding=1).view(B, C, H, W)
        target_gy_c = F.conv2d(target_flat, self.sobel_y, padding=1).view(B, C, H, W)
        
        # Weighted gradient loss
        diff_x = torch.abs(pred_gx - target_gx_c)
        diff_y = torch.abs(pred_gy - target_gy_c)
        
        # Higher weight on edges
        weighted_diff = (diff_x + diff_y) * (1 + edge_mask)
        
        return self.weight * weighted_diff.mean()

