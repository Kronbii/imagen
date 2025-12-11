"""
Color Statistics Loss for matching global color distribution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class ColorStatisticsLoss(nn.Module):
    """
    Color statistics loss for matching global mean and standard deviation.
    Ensures consistent color distribution between predicted and target images.
    
    L_color = λ_mean * |μ_pred - μ_target| + λ_std * |σ_pred - σ_target|
    """
    
    def __init__(
        self,
        mean_weight: float = 1.0,
        std_weight: float = 1.0,
        per_channel: bool = True,
    ):
        """
        Args:
            mean_weight: Weight for mean matching loss
            std_weight: Weight for std matching loss
            per_channel: Compute per-channel (RGB) statistics
        """
        super().__init__()
        
        self.mean_weight = mean_weight
        self.std_weight = std_weight
        self.per_channel = per_channel
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute color statistics loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            
        Returns:
            loss: Scalar color statistics loss
            stats: Dictionary with computed statistics
        """
        if self.per_channel:
            # Per-channel statistics
            # Reshape: (B, C, H*W)
            pred_flat = pred.flatten(2)
            target_flat = target.flatten(2)
            
            # Mean per channel
            pred_mean = pred_flat.mean(dim=2)    # (B, C)
            target_mean = target_flat.mean(dim=2)
            
            # Std per channel
            pred_std = pred_flat.std(dim=2)      # (B, C)
            target_std = target_flat.std(dim=2)
        else:
            # Global statistics
            pred_mean = pred.mean(dim=(1, 2, 3), keepdim=True).squeeze()
            target_mean = target.mean(dim=(1, 2, 3), keepdim=True).squeeze()
            
            pred_std = pred.std(dim=(1, 2, 3), keepdim=True).squeeze()
            target_std = target.std(dim=(1, 2, 3), keepdim=True).squeeze()
        
        # Compute losses
        mean_loss = F.l1_loss(pred_mean, target_mean)
        std_loss = F.l1_loss(pred_std, target_std)
        
        total_loss = self.mean_weight * mean_loss + self.std_weight * std_loss
        
        stats = {
            'pred_mean': pred_mean,
            'target_mean': target_mean,
            'pred_std': pred_std,
            'target_std': target_std,
            'mean_loss': mean_loss,
            'std_loss': std_loss,
        }
        
        return total_loss, stats


class HistogramMatchingLoss(nn.Module):
    """
    Histogram matching loss using soft histogram computation.
    Matches the color histogram distribution between images.
    """
    
    def __init__(
        self,
        num_bins: int = 64,
        sigma: float = 0.01,
        per_channel: bool = True,
    ):
        """
        Args:
            num_bins: Number of histogram bins
            sigma: Softness of bin assignment
            per_channel: Compute per-channel histograms
        """
        super().__init__()
        
        self.num_bins = num_bins
        self.sigma = sigma
        self.per_channel = per_channel
        
        # Bin centers
        bins = torch.linspace(0, 1, num_bins)
        self.register_buffer('bins', bins)
    
    def _soft_histogram(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute soft histogram using Gaussian kernels.
        
        Args:
            x: Input tensor (B, C, N) where N = H*W
            
        Returns:
            Soft histogram (B, C, num_bins)
        """
        B, C, N = x.shape
        
        # Expand dimensions for broadcasting
        x = x.unsqueeze(-1)  # (B, C, N, 1)
        bins = self.bins.view(1, 1, 1, -1)  # (1, 1, 1, num_bins)
        
        # Gaussian kernel for soft assignment
        weights = torch.exp(-(x - bins) ** 2 / (2 * self.sigma ** 2))
        
        # Sum over pixels to get histogram
        histogram = weights.sum(dim=2)  # (B, C, num_bins)
        
        # Normalize to probability distribution
        histogram = histogram / (histogram.sum(dim=-1, keepdim=True) + 1e-8)
        
        return histogram
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute histogram matching loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            
        Returns:
            loss: Scalar histogram loss
            stats: Dictionary with histogram data
        """
        # Clamp to [0, 1]
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)
        
        # Flatten spatial dimensions
        pred_flat = pred.flatten(2)    # (B, C, H*W)
        target_flat = target.flatten(2)
        
        # Compute soft histograms
        pred_hist = self._soft_histogram(pred_flat)
        target_hist = self._soft_histogram(target_flat)
        
        if not self.per_channel:
            # Average across channels
            pred_hist = pred_hist.mean(dim=1, keepdim=True)
            target_hist = target_hist.mean(dim=1, keepdim=True)
        
        # Earth Mover's Distance approximation (L1 on cumulative histograms)
        pred_cdf = pred_hist.cumsum(dim=-1)
        target_cdf = target_hist.cumsum(dim=-1)
        
        loss = F.l1_loss(pred_cdf, target_cdf)
        
        stats = {
            'pred_hist': pred_hist,
            'target_hist': target_hist,
        }
        
        return loss, stats


class ColorConsistencyLoss(nn.Module):
    """
    Color consistency loss using correlation and covariance matching.
    Ensures color relationships are preserved.
    """
    
    def __init__(
        self,
        covariance_weight: float = 1.0,
        correlation_weight: float = 1.0,
    ):
        super().__init__()
        
        self.covariance_weight = covariance_weight
        self.correlation_weight = correlation_weight
    
    def _compute_color_covariance(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute color covariance matrix.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Covariance matrix (B, C, C)
        """
        B, C, H, W = x.shape
        N = H * W
        
        # Flatten spatial: (B, C, N)
        x_flat = x.view(B, C, N)
        
        # Center the data
        mean = x_flat.mean(dim=2, keepdim=True)
        x_centered = x_flat - mean
        
        # Compute covariance: (B, C, C)
        cov = torch.bmm(x_centered, x_centered.transpose(1, 2)) / (N - 1)
        
        return cov
    
    def _compute_correlation(self, cov: torch.Tensor) -> torch.Tensor:
        """Convert covariance to correlation matrix."""
        # Diagonal elements (variances)
        diag = torch.diagonal(cov, dim1=1, dim2=2)
        std = torch.sqrt(diag + 1e-8)
        
        # Outer product of stds
        std_outer = std.unsqueeze(-1) * std.unsqueeze(-2)
        
        # Correlation
        corr = cov / (std_outer + 1e-8)
        
        return corr
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute color consistency loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            
        Returns:
            loss: Scalar consistency loss
            stats: Dictionary with covariance/correlation matrices
        """
        # Compute covariances
        pred_cov = self._compute_color_covariance(pred)
        target_cov = self._compute_color_covariance(target)
        
        # Compute correlations
        pred_corr = self._compute_correlation(pred_cov)
        target_corr = self._compute_correlation(target_cov)
        
        # Losses
        cov_loss = F.mse_loss(pred_cov, target_cov)
        corr_loss = F.mse_loss(pred_corr, target_corr)
        
        total_loss = (
            self.covariance_weight * cov_loss +
            self.correlation_weight * corr_loss
        )
        
        stats = {
            'pred_cov': pred_cov,
            'target_cov': target_cov,
            'pred_corr': pred_corr,
            'target_corr': target_corr,
            'cov_loss': cov_loss,
            'corr_loss': corr_loss,
        }
        
        return total_loss, stats


class WhiteBalanceLoss(nn.Module):
    """
    White balance consistency loss.
    Ensures neutral colors remain neutral.
    """
    
    def __init__(
        self,
        weight: float = 1.0,
        gray_threshold: float = 0.1,
    ):
        """
        Args:
            weight: Loss weight
            gray_threshold: Threshold for detecting gray pixels
        """
        super().__init__()
        
        self.weight = weight
        self.gray_threshold = gray_threshold
    
    def _detect_gray_pixels(self, x: torch.Tensor) -> torch.Tensor:
        """Detect approximately gray (neutral) pixels."""
        # Compute color variance per pixel
        mean_color = x.mean(dim=1, keepdim=True)
        color_var = ((x - mean_color) ** 2).mean(dim=1, keepdim=True)
        
        # Gray pixels have low color variance
        gray_mask = (color_var < self.gray_threshold ** 2).float()
        
        return gray_mask
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute white balance loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
            
        Returns:
            loss: Scalar white balance loss
            gray_mask: Detected gray pixels
        """
        # Detect gray pixels in target
        gray_mask = self._detect_gray_pixels(target)
        
        # For gray pixels, all channels should be similar
        pred_mean = pred.mean(dim=1, keepdim=True)
        target_mean = target.mean(dim=1, keepdim=True)
        
        # Channel deviation from mean
        pred_deviation = (pred - pred_mean) ** 2
        target_deviation = (target - target_mean) ** 2
        
        # Weighted by gray mask
        masked_pred_dev = pred_deviation * gray_mask
        masked_target_dev = target_deviation * gray_mask
        
        # Loss: pred should have similar color deviation as target on gray pixels
        loss = F.mse_loss(masked_pred_dev, masked_target_dev)
        
        return self.weight * loss, gray_mask

