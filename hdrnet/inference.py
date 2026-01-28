"""
Inference pipeline for trained HDRNet models.

Runs inference on preprocessed data and saves predictions as 16-bit PNGs.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from dataloader import MultiSetDataset
from hdrnet.config import load_config
from hdrnet.model import create_model
from hdrnet.utils import ensure_dir


logger = logging.getLogger(__name__)


def save_tensor_as_png(tensor: torch.Tensor, path: Path) -> None:
    """
    Save a tensor as a 16-bit PNG file.

    Args:
        tensor: (3, H, W) tensor in [0, 1] range
        path: Output path
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert to numpy (C, H, W) -> (H, W, C)
    img = tensor.cpu().numpy().transpose(1, 2, 0)

    # Clamp to [0, 1] and convert to 16-bit
    img = np.clip(img, 0.0, 1.0)
    img_uint16 = (img * 65535).astype(np.uint16)

    # Save as 16-bit PNG (need to use mode 'I;16' for each channel)
    # PIL doesn't directly support 16-bit RGB, so we save each channel
    # Actually, for simplicity, we'll save as 8-bit first, then upgrade
    # to proper 16-bit handling

    # For true 16-bit PNG support, use imageio or cv2
    try:
        import cv2

        # OpenCV expects BGR format
        img_bgr = img_uint16[:, :, ::-1]
        cv2.imwrite(str(path), img_bgr)
    except ImportError:
        # Fallback to 8-bit with PIL
        img_uint8 = (img * 255).astype(np.uint8)
        Image.fromarray(img_uint8).save(path)
        logger.warning(f"Saved as 8-bit (install opencv-python for 16-bit): {path}")


def save_guide_map(guide_map: torch.Tensor, path: Path) -> None:
    """
    Save guide map as grayscale PNG.

    Args:
        guide_map: (1, H, W) tensor in [0, 1] range
        path: Output path
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    img = guide_map.squeeze().cpu().numpy()
    img = np.clip(img, 0.0, 1.0)
    img_uint8 = (img * 255).astype(np.uint8)

    Image.fromarray(img_uint8, mode="L").save(path)


def run_inference(
    checkpoint_path: str,
    config_path: str,
    ingest_index_path: str,
    inputs_root: str,
    output_dir: str,
    save_intermediates: bool = False,
) -> None:
    """
    Run inference on preprocessed data.

    Args:
        checkpoint_path: Path to trained model checkpoint
        config_path: Path to configuration YAML
        ingest_index_path: Path to ingestion index
        inputs_root: Preprocessed inputs directory
        output_dir: Output directory for predictions
        save_intermediates: Whether to save intermediate outputs
    """
    progress = logging.getLogger("progress")

    # Load configuration
    config = load_config(config_path)
    logger.info(f"Loaded configuration from: {config_path}")

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Create model
    model = create_model(config.model)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    epoch = checkpoint.get("epoch", "unknown")
    logger.info(f"Loaded checkpoint from epoch {epoch}")

    # Create dataset (using inputs_root as targets_root placeholder)
    # We don't need actual targets for inference
    dataset = MultiSetDataset(
        ingest_index_path=ingest_index_path,
        inputs_root=inputs_root,
        targets_root=inputs_root,  # Placeholder - targets not used in inference
    )
    logger.info(f"Dataset: {len(dataset)} samples")

    # Setup output directory
    output_path = ensure_dir(Path(output_dir))
    logger.info(f"Output directory: {output_path}")

    # Process each sample
    progress.info(f"Processing {len(dataset)} samples...")

    with torch.no_grad():
        for idx in range(len(dataset)):
            try:
                sample = dataset[idx]
                group_id = sample["meta"]["group_id"]

                # Move data to device
                ambient = sample["ambient"].to(device)
                flash = sample["flash"].to(device)
                lights_on = sample["lights_on"].to(device)

                # Forward pass
                output, intermediates = model(ambient, flash, lights_on)

                # Save prediction
                pred_dir = output_path / group_id
                save_tensor_as_png(output, pred_dir / "prediction.png")

                # Save intermediates if requested
                if save_intermediates:
                    # Guide map
                    if "guide_map" in intermediates:
                        save_guide_map(
                            intermediates["guide_map"],
                            pred_dir / "guide_map.png",
                        )

                    # Reference image
                    if "reference" in intermediates:
                        save_tensor_as_png(
                            intermediates["reference"],
                            pred_dir / "reference.png",
                        )

                # Save manifest
                manifest = {
                    "group_id": group_id,
                    "checkpoint": str(checkpoint_path),
                    "num_ambient": sample["meta"]["num_ambient"],
                    "num_flash": sample["meta"]["num_flash"],
                    "num_lights_on": sample["meta"]["num_lights_on"],
                }

                import json

                with open(pred_dir / "manifest.json", "w") as f:
                    json.dump(manifest, f, indent=2)

                progress.info(f"  [{idx + 1}/{len(dataset)}] Processed {group_id}")

            except Exception as e:
                logger.error(f"Error processing sample {idx}: {e}")
                continue

    progress.info(f"Predictions saved to: {output_path}")


def main():
    """CLI entry point for inference."""
    import argparse

    parser = argparse.ArgumentParser(description="Run HDRNet inference")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Model checkpoint path"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument(
        "--ingest-index", type=str, required=True, help="Path to ingestion index"
    )
    parser.add_argument(
        "--inputs", type=str, required=True, help="Preprocessed inputs directory"
    )
    parser.add_argument(
        "--output", type=str, required=True, help="Output directory for predictions"
    )
    parser.add_argument(
        "--save-intermediates",
        action="store_true",
        help="Save intermediate outputs",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Setup progress logger
    progress = logging.getLogger("progress")
    progress.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    progress.addHandler(handler)
    progress.propagate = False

    run_inference(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        ingest_index_path=args.ingest_index,
        inputs_root=args.inputs,
        output_dir=args.output,
        save_intermediates=args.save_intermediates,
    )


if __name__ == "__main__":
    main()
