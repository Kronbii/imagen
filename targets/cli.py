"""
CLI entrypoint for targets module.
"""

import argparse
import logging
import sys
from pathlib import Path
import yaml

from targets.targets import process_targets_from_ingest


def setup_logging(verbose: bool, output_dir: Path) -> None:
    """
    Setup logging configuration.
    
    Console: Shows only WARNING and above, plus important INFO messages
    File: Shows everything (DEBUG and above if verbose, INFO otherwise)
    """
    # Create log file path
    log_file = output_dir / "targets.log"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine file log level
    file_level = logging.DEBUG if verbose else logging.INFO
    
    # Create formatters
    # File: timestamped with [module] column for easy grep/debugging
    # Console: warnings/errors only (progress logger handles milestone output)
    detailed_formatter = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  [%(name)s]  %(message)s",
        datefmt="%H:%M:%S",
    )
    simple_formatter = logging.Formatter("%(levelname)-8s  %(message)s")

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # Capture everything at root; handlers filter

    # Remove any existing handlers
    root_logger.handlers.clear()

    # File handler — persistent record, detailed
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(file_level)
    file_handler.setFormatter(detailed_formatter)
    root_logger.addHandler(file_handler)

    # Console handler — warnings and errors only
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(simple_formatter)
    root_logger.addHandler(console_handler)

    # Progress logger: key milestones to stdout, no formatting overhead
    progress_logger = logging.getLogger("progress")
    progress_handler = logging.StreamHandler(sys.stdout)
    progress_handler.setLevel(logging.INFO)
    progress_handler.setFormatter(logging.Formatter("%(message)s"))
    progress_logger.addHandler(progress_handler)
    progress_logger.setLevel(logging.INFO)
    progress_logger.propagate = False

    # Silence noisy third-party libraries
    # exifread emits DEBUG for every TIFF tag in every file — not useful in logs
    logging.getLogger("exifread").setLevel(logging.WARNING)
    logging.getLogger("rawpy").setLevel(logging.WARNING)


def load_config(config_path: Path) -> dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If config file doesn't exist
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    if config is None:
        config = {}
    
    return config


def main() -> int:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Stage 3: Convert final edited JPEGs to linear ML targets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to ingestion index JSON file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Root directory for target output",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of worker processes (0 = sequential, >1 = parallel, default: 0)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--preprocess-out",
        type=Path,
        default=None,
        help="Path to preprocessed-data root dir; if set, target.png is also copied there alongside the input frames",
    )

    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose, args.out)
    logger = logging.getLogger(__name__)
    progress = logging.getLogger("progress")
    
    try:
        # Load configuration
        config_dict = load_config(args.config)
        
        # Extract targets section or use defaults
        targets_config = config_dict.get("targets", {})
        
        # Merge with root config for base_path and listing folder
        if "root_dir" in config_dict:
            targets_config["root_dir"] = config_dict["root_dir"]
        if "listing_folder_name" in config_dict:
            targets_config["listing_folder_name"] = config_dict["listing_folder_name"]
        
        # CLI argument takes precedence over config
        workers = args.workers if args.workers != 0 else targets_config.get("workers", 1)
        
        # Show important info to console
        progress.info("=" * 60)
        progress.info("Target Preprocessing Pipeline (Stage 3)")
        progress.info("=" * 60)
        progress.info(f"Input: {args.input}")
        progress.info(f"Output: {args.out}")
        progress.info(f"Workers: {workers}")
        progress.info(f"Log file: {args.out / 'targets.log'}")
        
        logger.info(f"Starting target preprocessing with config: {args.config}")
        logger.info(f"Input JSON: {args.input}")
        logger.info(f"Output root: {args.out}")
        logger.info(f"Workers: {workers}")
        
        # Run preprocessing
        progress.info("\nStarting processing...")
        process_targets_from_ingest(
            ingest_index_path=str(args.input),
            output_root=str(args.out),
            config=targets_config,
            workers=workers,
            preprocess_out=args.preprocess_out,
        )
        
        progress.info("\n✅ Target preprocessing complete!")
        progress.info(f"Detailed logs saved to: {args.out / 'targets.log'}")
        logger.info("Target preprocessing complete!")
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


if __name__ == "__main__":
    sys.exit(main())

