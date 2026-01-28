"""
Bilateral grid operations for HDRNet.

Implements the core bilateral grid representation and slicing operations
for edge-aware image processing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class BilateralGrid(nn.Module):
    """
    Bilateral grid representation for image processing.

    The grid is indexed by (x, y, intensity) and stores affine
    transformation coefficients at each grid cell. Full-resolution
    output is obtained by trilinear interpolation (slicing).
    """

    def __init__(
        self,
        grid_h: int = 16,
        grid_w: int = 16,
        grid_d: int = 8,
        num_coefficients: int = 12,
    ):
        """
        Args:
            grid_h: Height of the bilateral grid
            grid_w: Width of the bilateral grid
            grid_d: Depth (intensity bins) of the bilateral grid
            num_coefficients: Number of affine coefficients (12 for 3x4 RGB)
        """
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.grid_d = grid_d
        self.num_coefficients = num_coefficients

    def slice(
        self,
        coefficients: torch.Tensor,
        guide_map: torch.Tensor,
        full_res_input: torch.Tensor,
    ) -> torch.Tensor:
        """
        Trilinear slicing of bilateral grid using guide map.

        For each pixel in the output, we:
        1. Compute 3D grid coordinates from (x, y, guide_intensity)
        2. Trilinearly interpolate coefficients from the grid
        3. Apply the affine transform to the input pixel

        Args:
            coefficients: (num_coeffs, grid_h, grid_w, grid_d) grid coefficients
            guide_map: (1, H, W) full resolution guide map in [0, 1]
            full_res_input: (3, H, W) full resolution RGB input

        Returns:
            output: (3, H, W) transformed full resolution image
        """
        _, H, W = full_res_input.shape
        device = coefficients.device

        # Create normalized coordinate grids for x and y
        # grid_sample expects coordinates in [-1, 1]
        y_coords = torch.linspace(-1, 1, H, device=device)
        x_coords = torch.linspace(-1, 1, W, device=device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")

        # Guide map provides the z (intensity) coordinate
        # Scale from [0, 1] to [-1, 1] for grid_sample
        zz = guide_map.squeeze(0) * 2 - 1  # (H, W)

        # Stack coordinates: (H, W, 3) with order (x, y, z) for grid_sample
        grid_coords = torch.stack([xx, yy, zz], dim=-1)  # (H, W, 3)

        # Reshape coefficients for grid_sample: (1, C, D, H, W)
        # PyTorch grid_sample expects (N, C, D, H, W) for 3D
        coeffs = coefficients.unsqueeze(0).permute(0, 1, 4, 2, 3)  # (1, num_coeffs, D, H_grid, W_grid)

        # Reshape grid coords for grid_sample: (1, H, W, 1, 3)
        # Note: grid_sample 3D expects grid of shape (N, D_out, H_out, W_out, 3)
        # We want to sample at each (x, y, z) location once
        grid = grid_coords.unsqueeze(0).unsqueeze(3)  # (1, H, W, 1, 3)

        # Sample coefficients at each pixel location
        # Output: (1, num_coeffs, H, W, 1)
        sampled = F.grid_sample(
            coeffs,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

        # Reshape to (num_coeffs, H, W)
        sampled = sampled.squeeze(0).squeeze(-1)  # (num_coeffs, H, W)

        # Apply affine transform
        # coefficients layout: [R_r, R_g, R_b, R_bias, G_r, G_g, G_b, G_bias, B_r, B_g, B_b, B_bias]
        # For each output channel: out_c = sum(coeff[c,i] * in[i]) + bias[c]
        output = self._apply_affine(sampled, full_res_input)

        return output

    def _apply_affine(
        self, coefficients: torch.Tensor, input_image: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply affine color transform using sliced coefficients.

        Args:
            coefficients: (12, H, W) affine coefficients
            input_image: (3, H, W) input RGB image

        Returns:
            (3, H, W) transformed image
        """
        # Split coefficients into 3 groups of 4 (one per output channel)
        # Each group: [weight_r, weight_g, weight_b, bias]
        r_coeffs = coefficients[0:4]  # (4, H, W)
        g_coeffs = coefficients[4:8]  # (4, H, W)
        b_coeffs = coefficients[8:12]  # (4, H, W)

        # Input channels
        r_in = input_image[0:1]  # (1, H, W)
        g_in = input_image[1:2]  # (1, H, W)
        b_in = input_image[2:3]  # (1, H, W)

        # Apply affine transforms
        r_out = (
            r_coeffs[0:1] * r_in
            + r_coeffs[1:2] * g_in
            + r_coeffs[2:3] * b_in
            + r_coeffs[3:4]
        )
        g_out = (
            g_coeffs[0:1] * r_in
            + g_coeffs[1:2] * g_in
            + g_coeffs[2:3] * b_in
            + g_coeffs[3:4]
        )
        b_out = (
            b_coeffs[0:1] * r_in
            + b_coeffs[1:2] * g_in
            + b_coeffs[2:3] * b_in
            + b_coeffs[3:4]
        )

        output = torch.cat([r_out, g_out, b_out], dim=0)  # (3, H, W)

        return output


class GuideMapNet(nn.Module):
    """
    Predicts guide map for bilateral slicing.

    The guide map controls how coefficients are indexed along
    the intensity dimension of the bilateral grid, enabling
    edge-aware processing.
    """

    def __init__(self, complexity: str = "full"):
        """
        Args:
            complexity: Guide map complexity
                - "full": Learnable convolutional guide network
                - "simple": Small convolutional network
                - "identity": Use input luminance directly
        """
        super().__init__()
        self.complexity = complexity

        if complexity == "full":
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 16, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=1),
                nn.Sigmoid(),
            )
        elif complexity == "simple":
            self.net = nn.Sequential(
                nn.Conv2d(3, 8, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(8, 1, kernel_size=1),
                nn.Sigmoid(),
            )
        elif complexity == "identity":
            # Use luminance directly
            self.net = None
            # ITU-R BT.601 luminance weights
            self.register_buffer(
                "luma_weights", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
            )
        else:
            raise ValueError(f"Unknown complexity: {complexity}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute guide map from input image.

        Args:
            x: (C, H, W) or (B, C, H, W) input image

        Returns:
            (1, H, W) or (B, 1, H, W) guide map in [0, 1]
        """
        squeeze = False
        if x.dim() == 3:
            x = x.unsqueeze(0)
            squeeze = True

        if self.complexity == "identity":
            # Compute luminance
            guide = (x * self.luma_weights).sum(dim=1, keepdim=True)
            guide = guide.clamp(0, 1)
        else:
            guide = self.net(x)

        if squeeze:
            guide = guide.squeeze(0)

        return guide


class CoefficientHead(nn.Module):
    """
    Predicts bilateral grid coefficients from feature maps.

    Takes low-resolution features and outputs the 3D bilateral grid
    of affine transformation coefficients.
    """

    def __init__(
        self,
        in_channels: int,
        grid_h: int = 16,
        grid_w: int = 16,
        grid_d: int = 8,
        num_coefficients: int = 12,
    ):
        """
        Args:
            in_channels: Number of input feature channels
            grid_h: Height of the bilateral grid
            grid_w: Width of the bilateral grid
            grid_d: Depth (intensity bins) of the bilateral grid
            num_coefficients: Number of affine coefficients
        """
        super().__init__()

        self.grid_h = grid_h
        self.grid_w = grid_w
        self.grid_d = grid_d
        self.num_coefficients = num_coefficients

        # Output channels = coefficients * depth
        out_channels = num_coefficients * grid_d

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
        )

        # Initialize to identity transform
        self._init_identity()

    def _init_identity(self):
        """Initialize coefficients to produce identity transform."""
        # Identity: R_out = R_in, G_out = G_in, B_out = B_in
        # Coefficients: [1,0,0,0, 0,1,0,0, 0,0,1,0] per grid cell
        nn.init.zeros_(self.conv[-1].weight)
        nn.init.zeros_(self.conv[-1].bias)

        # Set diagonal weights to 1 (identity matrix)
        # Layout: [R_r, R_g, R_b, R_b, G_r, G_g, G_b, G_b, B_r, B_g, B_b, B_b] * grid_d
        with torch.no_grad():
            bias = self.conv[-1].bias.view(self.num_coefficients, self.grid_d)
            # R_r (index 0), G_g (index 5), B_b (index 10)
            bias[0, :] = 1.0
            bias[5, :] = 1.0
            bias[10, :] = 1.0

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Predict bilateral grid coefficients.

        Args:
            features: (B, C, H', W') low-resolution features

        Returns:
            (B, num_coeffs, grid_h, grid_w, grid_d) bilateral grid
        """
        B = features.shape[0]

        # Resize features to grid dimensions
        features = F.interpolate(
            features, size=(self.grid_h, self.grid_w), mode="bilinear", align_corners=True
        )

        # Predict coefficients
        coeffs = self.conv(features)  # (B, num_coeffs * grid_d, grid_h, grid_w)

        # Reshape to 3D grid
        coeffs = coeffs.view(B, self.num_coefficients, self.grid_d, self.grid_h, self.grid_w)
        coeffs = coeffs.permute(0, 1, 3, 4, 2)  # (B, num_coeffs, grid_h, grid_w, grid_d)

        return coeffs
