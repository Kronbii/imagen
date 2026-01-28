"""
Low-resolution coefficient prediction network.

Processes low-resolution inputs and encoded set features to predict
bilateral grid coefficients.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from hdrnet.model.bilateral_grid import CoefficientHead


class ConvBlock(nn.Module):
    """Convolutional block with batch norm and ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class LowResEncoder(nn.Module):
    """
    Encoder network that processes low-resolution images.

    Creates hierarchical features at progressively lower resolutions.
    """

    def __init__(
        self,
        input_channels: int = 3,
        hidden_channels: List[int] = None,
    ):
        """
        Args:
            input_channels: Number of input channels
            hidden_channels: List of hidden channel sizes
        """
        super().__init__()

        if hidden_channels is None:
            hidden_channels = [32, 64, 128, 256]

        layers = []
        in_ch = input_channels

        for i, out_ch in enumerate(hidden_channels):
            # Downsample every other layer
            stride = 2 if i % 2 == 1 else 1
            layers.append(ConvBlock(in_ch, out_ch, stride=stride))
            in_ch = out_ch

        self.encoder = nn.Sequential(*layers)
        self.output_channels = hidden_channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode low-resolution input.

        Args:
            x: (B, C, H, W) input image

        Returns:
            (B, C', H', W') encoded features
        """
        return self.encoder(x)


class FeatureFusion(nn.Module):
    """
    Fuses set-encoded features with spatial features.

    Takes global set features and broadcasts them spatially,
    then combines with local image features.
    """

    def __init__(
        self,
        set_feature_dim: int,
        spatial_channels: int,
        output_channels: int,
    ):
        """
        Args:
            set_feature_dim: Dimension of set-encoded features
            spatial_channels: Number of spatial feature channels
            output_channels: Number of output channels
        """
        super().__init__()

        # Project set features to spatial dimension
        self.set_proj = nn.Sequential(
            nn.Linear(set_feature_dim, spatial_channels),
            nn.ReLU(inplace=True),
        )

        # Combine spatial and set features
        self.fusion = nn.Sequential(
            ConvBlock(spatial_channels * 2, output_channels),
            ConvBlock(output_channels, output_channels),
        )

    def forward(
        self, spatial_features: torch.Tensor, set_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse spatial and set features.

        Args:
            spatial_features: (B, C, H, W) spatial features from encoder
            set_features: (B, D) global set features

        Returns:
            (B, C', H, W) fused features
        """
        B, C, H, W = spatial_features.shape

        # Project and broadcast set features
        set_proj = self.set_proj(set_features)  # (B, C)
        set_spatial = set_proj.unsqueeze(-1).unsqueeze(-1).expand(B, -1, H, W)  # (B, C, H, W)

        # Concatenate and fuse
        combined = torch.cat([spatial_features, set_spatial], dim=1)  # (B, 2C, H, W)
        fused = self.fusion(combined)  # (B, C', H, W)

        return fused


class LowResNet(nn.Module):
    """
    Complete low-resolution network for coefficient prediction.

    Processes low-resolution reference image and fuses with set-encoded
    features to predict bilateral grid coefficients.
    """

    def __init__(
        self,
        input_channels: int = 3,
        hidden_channels: List[int] = None,
        set_feature_dim: int = 384,  # 128 * 3 sets
        grid_h: int = 16,
        grid_w: int = 16,
        grid_d: int = 8,
        num_coefficients: int = 12,
    ):
        """
        Args:
            input_channels: Number of input image channels
            hidden_channels: List of hidden channel sizes for encoder
            set_feature_dim: Total dimension of set-encoded features
            grid_h: Height of bilateral grid
            grid_w: Width of bilateral grid
            grid_d: Depth of bilateral grid
            num_coefficients: Number of affine coefficients
        """
        super().__init__()

        if hidden_channels is None:
            hidden_channels = [32, 64, 128, 256]

        # Low-res image encoder
        self.encoder = LowResEncoder(
            input_channels=input_channels,
            hidden_channels=hidden_channels,
        )

        # Feature fusion
        self.fusion = FeatureFusion(
            set_feature_dim=set_feature_dim,
            spatial_channels=self.encoder.output_channels,
            output_channels=hidden_channels[-1],
        )

        # Coefficient prediction head
        self.coeff_head = CoefficientHead(
            in_channels=hidden_channels[-1],
            grid_h=grid_h,
            grid_w=grid_w,
            grid_d=grid_d,
            num_coefficients=num_coefficients,
        )

    def forward(
        self,
        lowres_image: torch.Tensor,
        set_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict bilateral grid coefficients.

        Args:
            lowres_image: (B, 3, H, W) low-resolution reference image
            set_features: (B, D) concatenated set-encoded features

        Returns:
            (B, num_coeffs, grid_h, grid_w, grid_d) bilateral grid coefficients
        """
        # Encode low-res image
        spatial_features = self.encoder(lowres_image)  # (B, C, H', W')

        # Fuse with set features
        fused = self.fusion(spatial_features, set_features)  # (B, C', H', W')

        # Predict coefficients
        coefficients = self.coeff_head(fused)

        return coefficients


class ReferenceSelector(nn.Module):
    """
    Selects or merges a reference image from the input sets.

    The reference image is used for:
    1. Computing the guide map
    2. Applying the final bilateral transform
    """

    def __init__(self, mode: str = "middle_ambient"):
        """
        Args:
            mode: Reference selection mode
                - "middle_ambient": Use middle exposure from ambient set
                - "first_flash": Use first flash image
                - "learned_merge": Learn to merge exposures (not implemented)
        """
        super().__init__()
        self.mode = mode

    def forward(
        self,
        ambient: torch.Tensor,
        flash: torch.Tensor,
        lights_on: torch.Tensor,
    ) -> torch.Tensor:
        """
        Select reference image from input sets.

        Args:
            ambient: (Na, 3, H, W) ambient exposure stack
            flash: (Nf, 3, H, W) flash images
            lights_on: (Nl, 3, H, W) lights-on images

        Returns:
            (3, H, W) reference image
        """
        if self.mode == "middle_ambient":
            if ambient.shape[0] > 0:
                # Use middle exposure (typically 0 EV in bracket)
                middle_idx = ambient.shape[0] // 2
                return ambient[middle_idx]
            elif flash.shape[0] > 0:
                return flash[0]
            elif lights_on.shape[0] > 0:
                return lights_on[0]
            else:
                raise ValueError("All input sets are empty")

        elif self.mode == "first_flash":
            if flash.shape[0] > 0:
                return flash[0]
            elif ambient.shape[0] > 0:
                middle_idx = ambient.shape[0] // 2
                return ambient[middle_idx]
            elif lights_on.shape[0] > 0:
                return lights_on[0]
            else:
                raise ValueError("All input sets are empty")

        else:
            raise ValueError(f"Unknown reference selection mode: {self.mode}")
