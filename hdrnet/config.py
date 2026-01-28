"""
Configuration dataclasses for HDRNet module.

Provides typed configuration for model architecture, training, and inference.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional
import yaml


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    # Bilateral grid dimensions
    grid_height: int = 16
    grid_width: int = 16
    grid_depth: int = 8  # Intensity/luma bins

    # Coefficient dimensions (3x4 affine transform per RGB channel)
    num_coefficients: int = 12

    # Low-res network architecture
    lowres_channels: List[int] = field(default_factory=lambda: [32, 64, 128, 256])

    # Set encoder configuration
    set_encoder_type: str = "attention"  # "attention", "mean", "max"
    set_encoder_dim: int = 128
    set_encoder_channels: List[int] = field(default_factory=lambda: [32, 64, 128])

    # Guide map network complexity
    guide_complexity: str = "full"  # "full", "simple", "identity"

    # Input processing
    lowres_size: int = 256  # Size for low-res processing branch


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    # Basic training
    batch_size: int = 1  # Variable-length sets typically require batch_size=1
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    epochs: int = 100

    # Learning rate scheduling
    lr_scheduler: str = "cosine"  # "cosine", "step", "none"
    lr_warmup_epochs: int = 5

    # Loss weights
    l1_weight: float = 1.0
    perceptual_weight: float = 0.1
    ssim_weight: float = 0.1

    # Gradient clipping
    grad_clip_norm: float = 1.0

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    checkpoint_every: int = 5  # epochs
    save_best: bool = True

    # Validation
    val_split: float = 0.1
    val_every: int = 1  # epochs

    # Reproducibility
    seed: int = 42

    # Device
    device: str = "auto"  # "auto", "cuda", "cpu"


@dataclass
class InferenceConfig:
    """Inference configuration."""

    checkpoint_path: str = ""
    output_dir: str = "predictions"
    save_intermediates: bool = False  # Save grid coefficients, guide maps
    output_format: str = "png"  # "png", "exr"


@dataclass
class HDRNetConfig:
    """Complete HDRNet configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


def load_config(config_path: str, overrides: Optional[Dict[str, Any]] = None) -> HDRNetConfig:
    """
    Load HDRNet configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file
        overrides: Optional dictionary of config overrides from CLI

    Returns:
        HDRNetConfig instance
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        raw_config = yaml.safe_load(f)

    # Extract hdrnet section
    hdrnet_config = raw_config.get("hdrnet", {})

    # Build config objects
    model_dict = hdrnet_config.get("model", {})
    training_dict = hdrnet_config.get("training", {})
    inference_dict = hdrnet_config.get("inference", {})

    # Apply overrides
    if overrides:
        for key, value in overrides.items():
            if key.startswith("model."):
                model_dict[key[6:]] = value
            elif key.startswith("training."):
                training_dict[key[9:]] = value
            elif key.startswith("inference."):
                inference_dict[key[10:]] = value

    # Create config objects
    model_config = ModelConfig(**{k: v for k, v in model_dict.items() if hasattr(ModelConfig, k)})
    training_config = TrainingConfig(
        **{k: v for k, v in training_dict.items() if hasattr(TrainingConfig, k)}
    )
    inference_config = InferenceConfig(
        **{k: v for k, v in inference_dict.items() if hasattr(InferenceConfig, k)}
    )

    return HDRNetConfig(
        model=model_config,
        training=training_config,
        inference=inference_config,
    )


def get_default_config() -> HDRNetConfig:
    """Return default configuration."""
    return HDRNetConfig()
