"""
Variable-length set encoding for multi-exposure image sets.

Handles the challenge that Na (ambient), Nf (flash), and Nl (lights_on)
can vary per sample by encoding sets into fixed-dimension features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class AttentionPooling(nn.Module):
    """
    Attention-based pooling for aggregating variable-length sets.

    Learns to weight different images in the set based on their relevance.
    """

    def __init__(self, feature_dim: int):
        """
        Args:
            feature_dim: Dimension of input features
        """
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Aggregate features using learned attention weights.

        Args:
            features: (N, D) tensor of N image features, each D-dimensional
            mask: Optional (N,) boolean mask for valid images

        Returns:
            (D,) aggregated feature vector
        """
        if features.shape[0] == 0:
            # Return zero vector for empty sets
            return torch.zeros(features.shape[1], device=features.device, dtype=features.dtype)

        # Compute attention scores
        scores = self.attention(features)  # (N, 1)

        if mask is not None:
            # Mask out invalid positions with large negative value
            scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))

        # Softmax over set dimension
        weights = F.softmax(scores, dim=0)  # (N, 1)

        # Weighted sum
        aggregated = (weights * features).sum(dim=0)  # (D,)

        return aggregated


class ImageEncoder(nn.Module):
    """
    CNN encoder for individual images.

    Extracts spatial features and global features from each image.
    """

    def __init__(
        self,
        input_channels: int = 3,
        hidden_channels: List[int] = None,
        output_dim: int = 128,
    ):
        """
        Args:
            input_channels: Number of input channels (3 for RGB)
            hidden_channels: List of hidden channel sizes
            output_dim: Output feature dimension
        """
        super().__init__()

        if hidden_channels is None:
            hidden_channels = [32, 64, 128]

        layers = []
        in_ch = input_channels

        for out_ch in hidden_channels:
            layers.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ]
            )
            in_ch = out_ch

        self.conv = nn.Sequential(*layers)

        # Global average pooling + projection
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(hidden_channels[-1], output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode a single image.

        Args:
            x: (C, H, W) input image

        Returns:
            (D,) feature vector
        """
        # Add batch dimension if needed
        if x.dim() == 3:
            x = x.unsqueeze(0)

        features = self.conv(x)  # (1, C', H', W')
        pooled = self.pool(features)  # (1, C', 1, 1)
        pooled = pooled.view(pooled.size(0), -1)  # (1, C')
        output = self.fc(pooled)  # (1, D)

        return output.squeeze(0)  # (D,)


class SetEncoder(nn.Module):
    """
    Encodes variable-length image sets into fixed-dimension features.

    Uses a shared CNN encoder for each image, then aggregates with
    attention pooling to produce a single feature vector per set.
    """

    def __init__(
        self,
        input_channels: int = 3,
        output_dim: int = 128,
        hidden_channels: List[int] = None,
        encoder_type: str = "attention",
    ):
        """
        Args:
            input_channels: Number of input channels (3 for RGB)
            output_dim: Output feature dimension
            hidden_channels: Hidden channel sizes for image encoder
            encoder_type: Aggregation type ("attention", "mean", "max")
        """
        super().__init__()

        if hidden_channels is None:
            hidden_channels = [32, 64, 128]

        self.image_encoder = ImageEncoder(
            input_channels=input_channels,
            hidden_channels=hidden_channels,
            output_dim=output_dim,
        )

        self.encoder_type = encoder_type
        self.output_dim = output_dim

        if encoder_type == "attention":
            self.aggregator = AttentionPooling(output_dim)
        elif encoder_type in ("mean", "max"):
            self.aggregator = None
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

    def forward(
        self, image_set: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode a set of images into a fixed-dimension feature vector.

        Args:
            image_set: (N, C, H, W) tensor of N images
            mask: Optional (N,) boolean mask for valid images (handles padding)

        Returns:
            (D,) fixed-dimension set representation
        """
        n_images = image_set.shape[0]

        # Handle empty sets
        if n_images == 0:
            return torch.zeros(
                self.output_dim, device=image_set.device, dtype=image_set.dtype
            )

        # Encode each image
        features = []
        for i in range(n_images):
            feat = self.image_encoder(image_set[i])  # (D,)
            features.append(feat)

        features = torch.stack(features, dim=0)  # (N, D)

        # Aggregate
        if self.encoder_type == "attention":
            return self.aggregator(features, mask)
        elif self.encoder_type == "mean":
            if mask is not None:
                features = features * mask.unsqueeze(1).float()
                return features.sum(dim=0) / mask.sum().clamp(min=1)
            return features.mean(dim=0)
        elif self.encoder_type == "max":
            if mask is not None:
                features = features.masked_fill(~mask.unsqueeze(1), float("-inf"))
            return features.max(dim=0)[0]

        raise RuntimeError(f"Unknown encoder_type: {self.encoder_type}")


class MultiSetEncoder(nn.Module):
    """
    Encodes multiple image sets (ambient, flash, lights_on) into a combined feature.

    Each set gets its own encoder (with shared architecture but separate weights),
    and the outputs are concatenated.
    """

    def __init__(
        self,
        input_channels: int = 3,
        output_dim: int = 128,
        hidden_channels: List[int] = None,
        encoder_type: str = "attention",
        num_sets: int = 3,
    ):
        """
        Args:
            input_channels: Number of input channels (3 for RGB)
            output_dim: Output feature dimension per set
            hidden_channels: Hidden channel sizes for image encoder
            encoder_type: Aggregation type ("attention", "mean", "max")
            num_sets: Number of sets (default 3: ambient, flash, lights_on)
        """
        super().__init__()

        self.encoders = nn.ModuleList(
            [
                SetEncoder(
                    input_channels=input_channels,
                    output_dim=output_dim,
                    hidden_channels=hidden_channels,
                    encoder_type=encoder_type,
                )
                for _ in range(num_sets)
            ]
        )

        self.output_dim = output_dim * num_sets

    def forward(
        self,
        sets: List[torch.Tensor],
        masks: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Encode multiple image sets.

        Args:
            sets: List of (N_i, C, H, W) tensors for each set
            masks: Optional list of (N_i,) boolean masks

        Returns:
            (D * num_sets,) concatenated features
        """
        if masks is None:
            masks = [None] * len(sets)

        features = []
        for encoder, image_set, mask in zip(self.encoders, sets, masks):
            feat = encoder(image_set, mask)
            features.append(feat)

        return torch.cat(features, dim=0)
