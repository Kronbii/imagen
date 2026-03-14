#!/usr/bin/env python3
"""
Dataset ingestion CLI entrypoint.

Main entrypoint for the dataset ingestion module.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from ingest.config_loader import load_config, Config
from ingest.scanner import FileScanner
from ingest.exif_reader import ExifReader, RawExifData, JpgExifData
from ingest.grouper import Grouper
from ingest.detector import AmbientDetector
from ingest.bracket_analyzer import BracketAnalyzer
from ingest.writer import OutputWriter


def setup_logging(verbose: bool, log_file: Optional[Path] = None) -> None:
    """Configure logging.

    Console: INFO+ (DEBUG if verbose), no logger name — clean for interactive use.
    File:    same level, includes [module] column for debugging.
    exifread is silenced to WARNING (its DEBUG output is TIFF tag dumps — not useful).
    """
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()

    level = logging.DEBUG if verbose else logging.INFO

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(logging.Formatter("%(levelname)-8s  %(message)s"))
    root.addHandler(ch)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s  %(levelname)-8s  [%(name)s]  %(message)s",
            datefmt="%H:%M:%S",
        ))
        root.addHandler(fh)

    # Silence noisy third-party libraries
    logging.getLogger("exifread").setLevel(logging.WARNING)


def scan_and_read_exif(
    scanner: FileScanner, exif_reader: ExifReader
) -> Tuple[List[Tuple[Path, RawExifData]], List[Tuple[Path, JpgExifData]], List[Tuple[Path, str]]]:
    """
    Scan files and read EXIF data.
    
    Returns:
        Tuple of (valid_raws, valid_finals, ignored_raws)
        - valid_raws: List of (path, exif_data) tuples
        - valid_finals: List of (path, exif_data) tuples
        - ignored_raws: List of (path, reason) tuples for RAWs missing DateTimeOriginal
    """
    logger = logging.getLogger(__name__)
    
    # Scan for files
    raw_files, final_files = scanner.scan()
    
    # Read EXIF from RAWs
    valid_raws = []
    ignored_raws = []
    for raw_path in raw_files:
        try:
            exif_data = exif_reader.read_raw_exif(raw_path)
            if exif_data is None:
                ignored_raws.append((raw_path, "missing_datetimeoriginal"))
            else:
                valid_raws.append((raw_path, exif_data))
        except Exception as e:
            logger.error(f"Failed to process {raw_path}: {e}")
            ignored_raws.append((raw_path, f"exif_read_error: {str(e)}"))
    
    # Read EXIF from finals
    valid_finals = []
    for final_path in final_files:
        try:
            exif_data = exif_reader.read_jpg_exif(final_path)
            if exif_data is None:
                logger.warning(f"Ignoring final {final_path}: missing DateTimeOriginal")
            else:
                valid_finals.append((final_path, exif_data))
        except Exception as e:
            logger.error(f"Failed to process {final_path}: {e}")
            # Finals with missing EXIF are not added to valid_finals
    
    logger.info(
        f"EXIF reading complete: {len(valid_raws)} valid RAWs, {len(valid_finals)} valid finals, "
        f"{len(ignored_raws)} ignored RAWs"
    )
    
    return valid_raws, valid_finals, ignored_raws


def main() -> int:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Dataset ingestion module for photography ML pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry run mode (don't write output file)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    args = parser.parse_args()
    verbose = args.verbose or False

    # Phase 1: console-only logging (needed to report config errors)
    setup_logging(verbose)
    logger = logging.getLogger(__name__)

    try:
        # Load configuration
        config = load_config(args.config)

        # Phase 2: add file handler now that we know the output directory
        setup_logging(verbose, log_file=config.index_path.with_name("ingest.log"))
        logger = logging.getLogger(__name__)

        # Override dry_run if specified on CLI
        if args.dry_run:
            config.dry_run = True

        logger.info(f"Starting ingestion with config: {args.config}")
        logger.info(f"Root dir: {config.root_dir}")
        logger.info(f"Listing: {config.listing_folder_name}")
        logger.info(f"Dry run: {config.dry_run}")
        
        # Initialize components
        listing_path = config.root_dir / config.listing_folder_name
        scanner = FileScanner(
            listing_path=listing_path,
            raw_extensions=config.raw_extensions,
            final_extensions=config.final_extensions,
            extras_folder_names=config.extras_folder_names,
        )
        
        exif_reader = ExifReader()
        
        # Scan and read EXIF
        valid_raws, valid_finals, ignored_raws_exif = scan_and_read_exif(scanner, exif_reader)
        
        if not valid_finals:
            logger.error("No valid final JPGs found. Cannot proceed.")
            return 1
        
        # Group RAWs to finals
        grouper = Grouper()
        grouped_finals, ignored_raws_windows = grouper.group_raws_to_finals(
            valid_finals, valid_raws
        )
        
        # Combine ignored RAWs
        all_ignored_raws = ignored_raws_exif + ignored_raws_windows
        
        # Detect all ambient brackets
        ambient_detector = AmbientDetector(expected_ev_values=config.ambient_ev_values)
        all_brackets = {}
        
        for final_with_raws in grouped_finals:
            brackets = ambient_detector.detect_ambient_brackets(final_with_raws)
            if brackets:
                all_brackets[final_with_raws.final_path] = brackets
        
        total_brackets = sum(len(brackets) for brackets in all_brackets.values())
        logger.info(f"Detected {total_brackets} ambient bracket(s) across {len(all_brackets)} finals")
        
        # Analyze brackets to determine lights ON/OFF
        bracket_analyzer = BracketAnalyzer()
        bracket_analyses = {}
        
        for final_path, brackets in all_brackets.items():
            analyses = bracket_analyzer.analyze_brackets(brackets)
            bracket_analyses[final_path] = analyses
            logger.info(
                f"Analyzed {len(analyses)} bracket(s) for {final_path.name}: "
                f"{sum(1 for a in analyses if a.lights_state == 'lights_off')} lights_off, "
                f"{sum(1 for a in analyses if a.lights_state == 'lights_on')} lights_on"
            )
        
        # Write output
        writer = OutputWriter()
        writer.write_output(
            index_path=config.index_path,
            metadata_path=config.metadata_path,
            debug_path=config.debug_path,
            grouped_finals=grouped_finals,
            bracket_analyses=bracket_analyses,
            all_ignored_raws=all_ignored_raws,
            listing_name=config.listing_folder_name,
            dry_run=config.dry_run,
        )
        
        logger.info("Ingestion complete!")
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

