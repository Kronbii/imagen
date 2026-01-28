"""
CLI entrypoint for HDRNet module.

Provides commands for training, inference, and model export.
"""

import argparse
import logging
import sys
from pathlib import Path

from hdrnet.train import train_from_config
from hdrnet.inference import run_inference
from hdrnet.export import export_model


def setup_logging(verbose: bool, output_dir: Path) -> None:
    """
    Setup logging configuration.

    Console: Shows only WARNING and above, plus important INFO messages
    File: Shows everything (DEBUG and above if verbose, INFO otherwise)
    """
    # Create log file path
    log_file = output_dir / "hdrnet.log"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine file log level
    file_level = logging.DEBUG if verbose else logging.INFO

    # Create formatters
    detailed_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    simple_formatter = logging.Formatter("%(levelname)s - %(message)s")

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    # Remove any existing handlers
    root_logger.handlers.clear()

    # File handler - logs everything
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setLevel(file_level)
    file_handler.setFormatter(detailed_formatter)
    root_logger.addHandler(file_handler)

    # Console handler - only warnings and errors
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(simple_formatter)
    root_logger.addHandler(console_handler)

    # Create a special logger for important progress messages
    progress_logger = logging.getLogger("progress")
    progress_handler = logging.StreamHandler(sys.stdout)
    progress_handler.setLevel(logging.INFO)
    progress_handler.setFormatter(logging.Formatter("%(message)s"))
    progress_logger.addHandler(progress_handler)
    progress_logger.setLevel(logging.INFO)
    progress_logger.propagate = False


def _run_train(args) -> int:
    """Run training command."""
    setup_logging(args.verbose, args.output)
    logger = logging.getLogger(__name__)
    progress = logging.getLogger("progress")

    try:
        progress.info("=" * 60)
        progress.info("HDRNet Training")
        progress.info("=" * 60)
        progress.info(f"Config: {args.config}")
        progress.info(f"Ingest index: {args.ingest_index}")
        progress.info(f"Inputs: {args.inputs}")
        progress.info(f"Targets: {args.targets}")
        progress.info(f"Output: {args.output}")
        progress.info(f"Log file: {args.output / 'hdrnet.log'}")
        progress.info("")

        # Build overrides
        overrides = {}
        if args.epochs:
            overrides["training.epochs"] = args.epochs
        if args.lr:
            overrides["training.learning_rate"] = args.lr

        train_from_config(
            config_path=str(args.config),
            ingest_index_path=str(args.ingest_index),
            inputs_root=str(args.inputs),
            targets_root=str(args.targets),
            output_dir=str(args.output),
            overrides=overrides if overrides else None,
            resume_checkpoint=str(args.resume) if args.resume else None,
        )

        return 0

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return 1
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        return 1


def _run_inference(args) -> int:
    """Run inference command."""
    setup_logging(args.verbose, args.output)
    logger = logging.getLogger(__name__)
    progress = logging.getLogger("progress")

    try:
        progress.info("=" * 60)
        progress.info("HDRNet Inference")
        progress.info("=" * 60)
        progress.info(f"Checkpoint: {args.checkpoint}")
        progress.info(f"Config: {args.config}")
        progress.info(f"Inputs: {args.inputs}")
        progress.info(f"Output: {args.output}")
        progress.info("")

        run_inference(
            checkpoint_path=str(args.checkpoint),
            config_path=str(args.config),
            ingest_index_path=str(args.ingest_index),
            inputs_root=str(args.inputs),
            output_dir=str(args.output),
            save_intermediates=args.save_intermediates,
        )

        progress.info("Inference complete!")
        return 0

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        return 1


def _run_export(args) -> int:
    """Run export command."""
    logger = logging.getLogger(__name__)

    # Basic logging for export
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    try:
        logger.info("=" * 60)
        logger.info("HDRNet Model Export")
        logger.info("=" * 60)
        logger.info(f"Checkpoint: {args.checkpoint}")
        logger.info(f"Config: {args.config}")
        logger.info(f"Output: {args.output}")
        logger.info(f"Format: {args.format}")
        logger.info("")

        export_model(
            checkpoint_path=str(args.checkpoint),
            config_path=str(args.config),
            output_path=str(args.output),
            format=args.format,
        )

        logger.info("Export complete!")
        return 0

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        return 1


def main() -> int:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="HDRNet training and inference for multi-exposure fusion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Train a model:
    python -m hdrnet.cli train --config config.yaml --ingest-index ingestion_index.json \\
        --inputs preprocessed-data --targets target-data --output hdrnet-output

  Run inference:
    python -m hdrnet.cli infer --checkpoint hdrnet-output/checkpoints/best_model.pt \\
        --config config.yaml --ingest-index ingestion_index.json \\
        --inputs preprocessed-data --output predictions

  Export model:
    python -m hdrnet.cli export --checkpoint hdrnet-output/checkpoints/best_model.pt \\
        --config config.yaml --output model.pt --format torchscript
""",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train HDRNet model")
    train_parser.add_argument(
        "--config", type=Path, required=True, help="Path to config YAML"
    )
    train_parser.add_argument(
        "--ingest-index", type=Path, required=True, help="Path to ingestion index"
    )
    train_parser.add_argument(
        "--inputs", type=Path, required=True, help="Preprocessed inputs directory"
    )
    train_parser.add_argument(
        "--targets", type=Path, required=True, help="Preprocessed targets directory"
    )
    train_parser.add_argument(
        "--output",
        type=Path,
        default=Path("hdrnet-output"),
        help="Output directory",
    )
    train_parser.add_argument(
        "--epochs", type=int, default=None, help="Override epochs from config"
    )
    train_parser.add_argument(
        "--lr", type=float, default=None, help="Override learning rate"
    )
    train_parser.add_argument(
        "--resume", type=Path, default=None, help="Resume from checkpoint"
    )
    train_parser.add_argument(
        "--verbose", action="store_true", help="Verbose logging"
    )

    # Inference command
    infer_parser = subparsers.add_parser(
        "infer", help="Run inference with trained model"
    )
    infer_parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Model checkpoint path"
    )
    infer_parser.add_argument(
        "--config", type=Path, required=True, help="Path to config YAML"
    )
    infer_parser.add_argument(
        "--ingest-index", type=Path, required=True, help="Path to ingestion index"
    )
    infer_parser.add_argument(
        "--inputs", type=Path, required=True, help="Preprocessed inputs directory"
    )
    infer_parser.add_argument(
        "--output", type=Path, required=True, help="Output directory for predictions"
    )
    infer_parser.add_argument(
        "--save-intermediates",
        action="store_true",
        help="Save intermediate outputs (guide maps, coefficients)",
    )
    infer_parser.add_argument(
        "--verbose", action="store_true", help="Verbose logging"
    )

    # Export command
    export_parser = subparsers.add_parser("export", help="Export model for deployment")
    export_parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Model checkpoint path"
    )
    export_parser.add_argument(
        "--config", type=Path, required=True, help="Path to config YAML"
    )
    export_parser.add_argument(
        "--output", type=Path, required=True, help="Output path for exported model"
    )
    export_parser.add_argument(
        "--format",
        choices=["onnx", "torchscript"],
        default="torchscript",
        help="Export format",
    )

    args = parser.parse_args()

    if args.command == "train":
        return _run_train(args)
    elif args.command == "infer":
        return _run_inference(args)
    elif args.command == "export":
        return _run_export(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
