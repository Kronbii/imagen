"""
Loss functions for HDRNet training.

Combines multiple loss terms for high-quality image enhancement:
- L1 loss for pixel-level accuracy
- Perceptual loss for visual quality
- SSIM loss for structural similarity
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import torchvision.models as models


class PerceptualLoss(nn.Module):
    """
    VGG-based perceptual loss.

    Compares features at multiple layers of a pretrained VGG network
    to encourage perceptually similar outputs.
    """

    def __init__(
        self,
        layers: Optional[list] = None,
        weights: Optional[list] = None,
        normalize_input: bool = True,
    ):
        """
        Args:
            layers: VGG layer indices to use for feature extraction
            weights: Weights for each layer's contribution
            normalize_input: If True, normalize input to ImageNet stats
        """
        super().__init__()

        if layers is None:
            # Default: relu1_2, relu2_2, relu3_3, relu4_3
            layers = [3, 8, 15, 22]

        if weights is None:
            weights = [1.0] * len(layers)

        self.layers = layers
        self.weights = weights
        self.normalize_input = normalize_input

        # Load pretrained VGG16
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

        # Extract feature layers
        self.features = nn.ModuleList()
        prev_layer = 0
        for layer_idx in layers:
            self.features.append(
                nn.Sequential(*list(vgg.features.children())[prev_layer : layer_idx + 1])
            )
            prev_layer = layer_idx + 1

        # Freeze weights
        for param in self.parameters():
            param.requires_grad = False

        # ImageNet normalization
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input to ImageNet statistics."""
        if self.normalize_input:
            return (x - self.mean) / self.std
        return x

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute perceptual loss.

        Args:
            output: (B, 3, H, W) model output
            target: (B, 3, H, W) ground truth

        Returns:
            Scalar perceptual loss
        """
        # Normalize inputs
        output = self._normalize(output)
        target = self._normalize(target)

        loss = 0.0
        out_feat = output
        tgt_feat = target

        for i, layer in enumerate(self.features):
            out_feat = layer(out_feat)
            tgt_feat = layer(tgt_feat)
            loss += self.weights[i] * F.l1_loss(out_feat, tgt_feat)

        return loss


class SSIMLoss(nn.Module):
    """
    Structural Similarity (SSIM) loss.

    Measures structural similarity between images, considering
    luminance, contrast, and structure.
    """

    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        """
        Args:
            window_size: Size of the Gaussian window
            sigma: Standard deviation of Gaussian window
        """
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.C1 = 0.01**2
        self.C2 = 0.03**2

        # Create Gaussian window
        window = self._create_gaussian_window(window_size, sigma)
        self.register_buffer("window", window)

    def _create_gaussian_window(self, size: int, sigma: float) -> torch.Tensor:
        """Create 2D Gaussian window."""
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-(coords**2) / (2 * sigma**2))
        g = g / g.sum()
        window = g.unsqueeze(0) * g.unsqueeze(1)
        window = window.unsqueeze(0).unsqueeze(0)
        return window

    def _ssim(
        self, x: torch.Tensor, y: torch.Tensor, window: torch.Tensor
    ) -> torch.Tensor:
        """Compute SSIM for a single channel."""
        C = x.shape[1]

        # Expand window for all channels
        window = window.expand(C, 1, -1, -1)

        # Compute means
        mu_x = F.conv2d(x, window, padding=self.window_size // 2, groups=C)
        mu_y = F.conv2d(y, window, padding=self.window_size // 2, groups=C)

        mu_x_sq = mu_x**2
        mu_y_sq = mu_y**2
        mu_xy = mu_x * mu_y

        # Compute variances
        sigma_x_sq = (
            F.conv2d(x**2, window, padding=self.window_size // 2, groups=C) - mu_x_sq
        )
        sigma_y_sq = (
            F.conv2d(y**2, window, padding=self.window_size // 2, groups=C) - mu_y_sq
        )
        sigma_xy = (
            F.conv2d(x * y, window, padding=self.window_size // 2, groups=C) - mu_xy
        )

        # SSIM formula
        ssim_map = ((2 * mu_xy + self.C1) * (2 * sigma_xy + self.C2)) / (
            (mu_x_sq + mu_y_sq + self.C1) * (sigma_x_sq + sigma_y_sq + self.C2)
        )

        return ssim_map.mean()

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute SSIM loss (1 - SSIM).

        Args:
            output: (B, 3, H, W) model output
            target: (B, 3, H, W) ground truth

        Returns:
            Scalar SSIM loss
        """
        ssim_value = self._ssim(output, target, self.window)
        return 1.0 - ssim_value


class GradientLoss(nn.Module):
    """
    Image gradient loss.

    Encourages similar edge structure between output and target.
    """

    def __init__(self):
        super().__init__()
        # Sobel filters
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)

        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute gradient loss.

        Args:
            output: (B, 3, H, W) model output
            target: (B, 3, H, W) ground truth

        Returns:
            Scalar gradient loss
        """
        # Convert to grayscale
        output_gray = 0.299 * output[:, 0:1] + 0.587 * output[:, 1:2] + 0.114 * output[:, 2:3]
        target_gray = 0.299 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.114 * target[:, 2:3]

        # Compute gradients
        out_gx = F.conv2d(output_gray, self.sobel_x, padding=1)
        out_gy = F.conv2d(output_gray, self.sobel_y, padding=1)
        tgt_gx = F.conv2d(target_gray, self.sobel_x, padding=1)
        tgt_gy = F.conv2d(target_gray, self.sobel_y, padding=1)

        # L1 loss on gradients
        loss = F.l1_loss(out_gx, tgt_gx) + F.l1_loss(out_gy, tgt_gy)

        return loss


class HDRNetLoss(nn.Module):
    """
    Combined loss function for HDRNet training.

    Combines multiple loss terms with configurable weights.
    """

    def __init__(
        self,
        l1_weight: float = 1.0,
        perceptual_weight: float = 0.1,
        ssim_weight: float = 0.1,
        gradient_weight: float = 0.0,
    ):
        """
        Args:
            l1_weight: Weight for L1 loss
            perceptual_weight: Weight for perceptual loss
            ssim_weight: Weight for SSIM loss
            gradient_weight: Weight for gradient loss
        """
        super().__init__()

        self.l1_weight = l1_weight
        self.perceptual_weight = perceptual_weight
        self.ssim_weight = ssim_weight
        self.gradient_weight = gradient_weight

        self.l1_loss = nn.L1Loss()

        if perceptual_weight > 0:
            self.perceptual_loss = PerceptualLoss()
        else:
            self.perceptual_loss = None

        if ssim_weight > 0:
            self.ssim_loss = SSIMLoss()
        else:
            self.ssim_loss = None

        if gradient_weight > 0:
            self.gradient_loss = GradientLoss()
        else:
            self.gradient_loss = None

    def forward(
        self, output: torch.Tensor, target: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute combined loss.

        Args:
            output: (B, 3, H, W) model output
            target: (B, 3, H, W) ground truth

        Returns:
            total_loss: Weighted sum of all losses
            loss_dict: Dictionary with individual loss components
        """
        loss_dict = {}

        # L1 loss
        l1 = self.l1_loss(output, target)
        loss_dict["l1"] = l1
        total = self.l1_weight * l1

        # Perceptual loss
        if self.perceptual_loss is not None:
            perceptual = self.perceptual_loss(output, target)
            loss_dict["perceptual"] = perceptual
            total = total + self.perceptual_weight * perceptual

        # SSIM loss
        if self.ssim_loss is not None:
            ssim = self.ssim_loss(output, target)
            loss_dict["ssim"] = ssim
            total = total + self.ssim_weight * ssim

        # Gradient loss
        if self.gradient_loss is not None:
            gradient = self.gradient_loss(output, target)
            loss_dict["gradient"] = gradient
            total = total + self.gradient_weight * gradient

        loss_dict["total"] = total

        return total, loss_dict
