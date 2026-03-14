"""
CLI entrypoint for preprocessing module.
"""

import argparse
import logging
import sys
from pathlib import Path
import yaml

from preprocess.preprocess import preprocess_from_json


def setup_logging(verbose: bool, output_dir: Path) -> None:
    """
    Setup logging configuration.
    
    Console: Shows only WARNING and above, plus important INFO messages
    File: Shows everything (DEBUG and above if verbose, INFO otherwise)
    """
    # Create log file path
    log_file = output_dir / "preprocess.log"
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
        description="Preprocessing module for converting RAW files to ML-ready 16-bit linear PNGs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to ingest JSON file (metadata_path from ingest stage)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Root directory for preprocessed output",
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
        help="Number of worker processes (0 = sequential/1 worker for memory efficiency, >1 = parallel, default: 0)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--verify-lensfun",
        action="store_true",
        help="Verify lens correction setup and exit",
    )
    lens_correction_group = parser.add_mutually_exclusive_group()
    lens_correction_group.add_argument(
        "--lens-correction",
        action="store_true",
        dest="enable_lens_correction",
        default=None,
        help="Enable lens correction (overrides config)",
    )
    lens_correction_group.add_argument(
        "--no-lens-correction",
        action="store_false",
        dest="enable_lens_correction",
        help="Disable lens correction (overrides config)",
    )
    
    args = parser.parse_args()
    
    # Handle lensfun verification
    if args.verify_lensfun:
        from preprocess.lens_correction import verify_lens_correction_setup
        result = verify_lens_correction_setup()
        
        print("=" * 60)
        print("Lens Correction Verification")
        print("=" * 60)
        print(f"lensfunpy available: {result['lensfun_available']}")
        print(f"Database accessible: {result['database_accessible']}")
        
        if result['sample_cameras']:
            print(f"\nSample cameras found:")
            for cam in result['sample_cameras']:
                print(f"  - {cam}")
        
        if result['warnings']:
            print(f"\nWarnings:")
            for warning in result['warnings']:
                print(f"  - {warning}")
        
        if result['errors']:
            print(f"\nErrors:")
            for error in result['errors']:
                print(f"  - {error}")
        
        if not result['lensfun_available']:
            print("\n❌ lensfunpy is not available.")
            return 1
        
        if not result['database_accessible']:
            print("\n❌ Cannot access lensfun database.")
            return 1
        
        print("\n✅ Lens correction setup looks good!")
        return 0
    
    # Setup logging
    setup_logging(args.verbose, args.out)
    logger = logging.getLogger(__name__)
    progress = logging.getLogger("progress")
    
    try:
        # Load configuration
        config_dict = load_config(args.config)
        
        # Extract preprocess section or use defaults
        preprocess_config = config_dict.get("preprocess", {})
        
        # CLI argument takes precedence over config
        workers = args.workers if args.workers != 0 else preprocess_config.get("workers", 0)
        
        # Show important info to console
        progress.info("=" * 60)
        progress.info("Preprocessing Pipeline")
        progress.info("=" * 60)
        progress.info(f"Input: {args.input}")
        progress.info(f"Output: {args.out}")
        progress.info(f"Workers: {workers}")
        progress.info(f"Log file: {args.out / 'preprocess.log'}")
        
        # Handle lens correction flag (CLI overrides config)
        if hasattr(args, 'enable_lens_correction') and args.enable_lens_correction is not None:
            # Initialize lensfun config if it doesn't exist
            if "lensfun" not in preprocess_config:
                preprocess_config["lensfun"] = {}
            preprocess_config["lensfun"]["enabled"] = args.enable_lens_correction
            lens_status = "ENABLED" if args.enable_lens_correction else "DISABLED"
            progress.info(f"Lens correction: {lens_status} (via CLI flag)")
            logger.info(f"Lens correction: {lens_status} (via CLI flag)")
        else:
            # Use config value
            lens_correction_enabled = preprocess_config.get("lensfun", {}).get("enabled", True)
            lens_status = "ENABLED" if lens_correction_enabled else "DISABLED"
            progress.info(f"Lens correction: {lens_status} (from config)")
            logger.info(f"Lens correction: {lens_status} (from config)")
        
        logger.info(f"Starting preprocessing with config: {args.config}")
        logger.info(f"Input JSON: {args.input}")
        logger.info(f"Output root: {args.out}")
        logger.info(f"Workers: {workers}")
        
        # Run preprocessing
        progress.info("\nStarting processing...")
        preprocess_from_json(
            input_json_path=str(args.input),
            output_root=str(args.out),
            config=preprocess_config,
            workers=workers
        )
        
        progress.info("\n✅ Preprocessing complete!")
        progress.info(f"Detailed logs saved to: {args.out / 'preprocess.log'}")
        logger.info("Preprocessing complete!")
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

