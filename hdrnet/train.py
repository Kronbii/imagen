"""
Training orchestration for HDRNet.

Entry point for training HDRNet models using the imagen data pipeline.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import torch
from torch.utils.data import random_split

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from dataloader import MultiSetDataset, create_dataloader
from hdrnet.config import HDRNetConfig, load_config
from hdrnet.model import create_model
from hdrnet.trainer import HDRNetTrainer
from hdrnet.utils import ensure_dir


logger = logging.getLogger(__name__)


def train_from_config(
    config_path: str,
    ingest_index_path: str,
    inputs_root: str,
    targets_root: str,
    output_dir: str,
    overrides: Optional[Dict[str, Any]] = None,
    resume_checkpoint: Optional[str] = None,
) -> None:
    """
    Main training function.

    Args:
        config_path: Path to YAML configuration
        ingest_index_path: Path to ingestion index JSON
        inputs_root: Preprocessed inputs directory
        targets_root: Preprocessed targets directory
        output_dir: Output directory for checkpoints and logs
        overrides: Optional config overrides from CLI
        resume_checkpoint: Optional checkpoint path to resume from
    """
    # Load configuration
    config = load_config(config_path, overrides)

    # Create output directories
    output_path = ensure_dir(Path(output_dir))
    checkpoint_dir = ensure_dir(output_path / config.training.checkpoint_dir)

    logger.info(f"Configuration loaded from: {config_path}")
    logger.info(f"Output directory: {output_path}")

    # Set random seed for reproducibility
    torch.manual_seed(config.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.training.seed)

    # Create dataset
    logger.info(f"Loading dataset from: {inputs_root}")
    if config.training.max_dim:
        logger.info(f"Training-time max_dim resize enabled: {config.training.max_dim}")
    if config.training.max_images_per_set:
        logger.info(
            f"Training-time max_images_per_set enabled: "
            f"{config.training.max_images_per_set}"
        )
    full_dataset = MultiSetDataset(
        ingest_index_path=ingest_index_path,
        inputs_root=inputs_root,
        targets_root=targets_root,
        target_max_dim=config.training.max_dim,
        max_images_per_set=config.training.max_images_per_set,
    )
    logger.info(f"Total samples: {len(full_dataset)}")

    # Split into train/val
    val_size = int(len(full_dataset) * config.training.val_split)
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.training.seed),
    )

    logger.info(f"Train samples: {train_size}")
    logger.info(f"Validation samples: {val_size}")

    # Create dataloaders
    # batch_size=1 for variable-length sets (Na, Nf, Nl differ per sample)
    train_loader = create_dataloader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=0,  # Variable-length data works best with single worker
        use_padded_collate=True,
    )

    val_loader = None
    if val_size > 0:
        val_loader = create_dataloader(
            val_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=0,
            use_padded_collate=True,
        )

    # Create model
    logger.info("Creating model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(config.model)

    # Resume from checkpoint if specified
    start_epoch = 0
    trainer = HDRNetTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config.training,
        output_dir=str(output_path),
        device=device,
    )

    if resume_checkpoint:
        start_epoch = trainer.load_checkpoint(resume_checkpoint)
        logger.info(f"Resumed from checkpoint, starting at epoch {start_epoch}")

    # Run training
    logger.info("Starting training...")
    trainer.train(start_epoch=start_epoch)

    logger.info("Training complete!")


def main():
    """CLI entry point for training."""
    import argparse

    parser = argparse.ArgumentParser(description="Train HDRNet model")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument(
        "--ingest-index", type=str, required=True, help="Path to ingestion index"
    )
    parser.add_argument(
        "--inputs", type=str, required=True, help="Preprocessed inputs directory"
    )
    parser.add_argument(
        "--targets", type=str, required=True, help="Preprocessed targets directory"
    )
    parser.add_argument(
        "--output", type=str, default="hdrnet-output", help="Output directory"
    )
    parser.add_argument("--epochs", type=int, help="Override epochs from config")
    parser.add_argument("--lr", type=float, help="Override learning rate from config")
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Build overrides from CLI args
    overrides = {}
    if args.epochs:
        overrides["training.epochs"] = args.epochs
    if args.lr:
        overrides["training.learning_rate"] = args.lr

    # Run training
    train_from_config(
        config_path=args.config,
        ingest_index_path=args.ingest_index,
        inputs_root=args.inputs,
        targets_root=args.targets,
        output_dir=args.output,
        overrides=overrides if overrides else None,
        resume_checkpoint=args.resume,
    )


if __name__ == "__main__":
    main()
