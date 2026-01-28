"""
Main HDRNet model for multi-exposure fusion.

Composes all components (set encoders, bilateral grid, coefficient network)
into a complete model for learning professional photo editing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple

from hdrnet.config import ModelConfig
from hdrnet.model.set_encoder import SetEncoder
from hdrnet.model.bilateral_grid import BilateralGrid, GuideMapNet
from hdrnet.model.lowres_net import LowResNet, ReferenceSelector


class HDRNet(nn.Module):
    """
    HDRNet adapted for multi-exposure fusion.

    Architecture:
    1. Encode each input set (ambient, flash, lights_on) using SetEncoder
    2. Select/merge a reference image from inputs
    3. Downsample reference for low-res processing
    4. Fuse set features and predict bilateral grid coefficients
    5. Compute guide map from full-res reference
    6. Apply bilateral slicing to produce output
    """

    def __init__(self, config: ModelConfig):
        """
        Args:
            config: Model configuration
        """
        super().__init__()
        self.config = config

        # Set encoders (one per set type)
        encoder_kwargs = dict(
            input_channels=3,
            output_dim=config.set_encoder_dim,
            hidden_channels=config.set_encoder_channels,
            encoder_type=config.set_encoder_type,
        )
        self.ambient_encoder = SetEncoder(**encoder_kwargs)
        self.flash_encoder = SetEncoder(**encoder_kwargs)
        self.lights_on_encoder = SetEncoder(**encoder_kwargs)

        # Total set feature dimension (3 sets * dim per set)
        set_feature_dim = config.set_encoder_dim * 3

        # Low-res coefficient network
        self.lowres_net = LowResNet(
            input_channels=3,
            hidden_channels=config.lowres_channels,
            set_feature_dim=set_feature_dim,
            grid_h=config.grid_height,
            grid_w=config.grid_width,
            grid_d=config.grid_depth,
            num_coefficients=config.num_coefficients,
        )

        # Guide map network
        self.guide_net = GuideMapNet(complexity=config.guide_complexity)

        # Bilateral grid for slicing
        self.bilateral_grid = BilateralGrid(
            grid_h=config.grid_height,
            grid_w=config.grid_width,
            grid_d=config.grid_depth,
            num_coefficients=config.num_coefficients,
        )

        # Reference image selector
        self.reference_selector = ReferenceSelector(mode="middle_ambient")

        # Low-res size for coefficient prediction
        self.lowres_size = config.lowres_size

    def forward(
        self,
        ambient: torch.Tensor,
        flash: torch.Tensor,
        lights_on: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Process multi-exposure inputs to produce enhanced output.

        Args:
            ambient: (Na, 3, H, W) ambient exposure stack
            flash: (Nf, 3, H, W) flash images
            lights_on: (Nl, 3, H, W) lights-on images

        Returns:
            output: (3, H, W) enhanced/fused image
            intermediates: dict with coefficients, guide_map, reference, etc.
        """
        # Get full resolution dimensions
        if ambient.shape[0] > 0:
            _, _, H, W = ambient.shape
        elif flash.shape[0] > 0:
            _, _, H, W = flash.shape
        elif lights_on.shape[0] > 0:
            _, _, H, W = lights_on.shape
        else:
            raise ValueError("All input sets are empty")

        device = ambient.device if ambient.shape[0] > 0 else flash.device

        # Encode each set
        ambient_feat = self.ambient_encoder(ambient)  # (D,)
        flash_feat = self.flash_encoder(flash)  # (D,)
        lights_on_feat = self.lights_on_encoder(lights_on)  # (D,)

        # Concatenate set features
        set_features = torch.cat([ambient_feat, flash_feat, lights_on_feat], dim=0)  # (3D,)
        set_features = set_features.unsqueeze(0)  # (1, 3D) for batch dimension

        # Select reference image
        reference = self.reference_selector(ambient, flash, lights_on)  # (3, H, W)

        # Downsample reference for low-res processing
        lowres_ref = F.interpolate(
            reference.unsqueeze(0),
            size=(self.lowres_size, self.lowres_size),
            mode="bilinear",
            align_corners=True,
        )  # (1, 3, lowres_size, lowres_size)

        # Predict bilateral grid coefficients
        coefficients = self.lowres_net(lowres_ref, set_features)  # (1, num_coeffs, gh, gw, gd)
        coefficients = coefficients.squeeze(0)  # (num_coeffs, gh, gw, gd)

        # Compute guide map at full resolution
        guide_map = self.guide_net(reference)  # (1, H, W)

        # Apply bilateral slicing
        output = self.bilateral_grid.slice(coefficients, guide_map, reference)  # (3, H, W)

        # Clamp output to valid range
        output = output.clamp(0, 1)

        # Collect intermediates for visualization/debugging
        intermediates = {
            "coefficients": coefficients,
            "guide_map": guide_map,
            "reference": reference,
            "set_features": set_features,
            "ambient_feat": ambient_feat,
            "flash_feat": flash_feat,
            "lights_on_feat": lights_on_feat,
        }

        return output, intermediates


class HDRNetBatched(nn.Module):
    """
    Batched version of HDRNet for padded inputs.

    Use this when training with batch_size > 1 using the padded collate function.
    """

    def __init__(self, config: ModelConfig):
        """
        Args:
            config: Model configuration
        """
        super().__init__()
        self.hdrnet = HDRNet(config)

    def forward(
        self,
        ambient: torch.Tensor,
        flash: torch.Tensor,
        lights_on: torch.Tensor,
        ambient_mask: Optional[torch.Tensor] = None,
        flash_mask: Optional[torch.Tensor] = None,
        lights_on_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Process batched multi-exposure inputs.

        Args:
            ambient: (B, Na_max, 3, H, W) padded ambient stack
            flash: (B, Nf_max, 3, H, W) padded flash stack
            lights_on: (B, Nl_max, 3, H, W) padded lights_on stack
            ambient_mask: (B, Na_max) boolean mask for valid ambient images
            flash_mask: (B, Nf_max) boolean mask for valid flash images
            lights_on_mask: (B, Nl_max) boolean mask for valid lights_on images

        Returns:
            output: (B, 3, H, W) enhanced images
            intermediates: dict with batched intermediates
        """
        B = ambient.shape[0]
        outputs = []
        all_intermediates = []

        for i in range(B):
            # Extract valid images for this sample
            amb_i = ambient[i]  # (Na_max, 3, H, W)
            flash_i = flash[i]  # (Nf_max, 3, H, W)
            lights_i = lights_on[i]  # (Nl_max, 3, H, W)

            if ambient_mask is not None:
                amb_i = amb_i[ambient_mask[i]]
            if flash_mask is not None:
                flash_i = flash_i[flash_mask[i]]
            if lights_on_mask is not None:
                lights_i = lights_i[lights_on_mask[i]]

            # Process single sample
            out_i, inter_i = self.hdrnet(amb_i, flash_i, lights_i)
            outputs.append(out_i)
            all_intermediates.append(inter_i)

        # Stack outputs
        output = torch.stack(outputs, dim=0)  # (B, 3, H, W)

        # Aggregate intermediates (just return first for now)
        intermediates = all_intermediates[0] if all_intermediates else {}

        return output, intermediates


def create_model(config: ModelConfig, batched: bool = False) -> nn.Module:
    """
    Factory function to create HDRNet model.

    Args:
        config: Model configuration
        batched: If True, create batched version for padded inputs

    Returns:
        HDRNet or HDRNetBatched model
    """
    if batched:
        return HDRNetBatched(config)
    return HDRNet(config)
