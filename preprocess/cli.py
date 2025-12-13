"""
CLI entrypoint for preprocessing module.
"""

import argparse
import logging
import sys
from pathlib import Path
import yaml

from preprocess.preprocess import preprocess_from_json


def setup_logging(verbose: bool) -> None:
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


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
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    try:
        # Load configuration
        config_dict = load_config(args.config)
        
        # Extract preprocess section or use defaults
        preprocess_config = config_dict.get("preprocess", {})
        
        # CLI argument takes precedence over config
        workers = args.workers if args.workers != 0 else preprocess_config.get("workers", 0)
        
        logger.info(f"Starting preprocessing with config: {args.config}")
        logger.info(f"Input JSON: {args.input}")
        logger.info(f"Output root: {args.out}")
        logger.info(f"Workers: {workers}")
        
        # Run preprocessing
        preprocess_from_json(
            input_json_path=str(args.input),
            output_root=str(args.out),
            config=preprocess_config,
            workers=workers
        )
        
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

