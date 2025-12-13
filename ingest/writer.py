"""
JSON writer module for producing structured output.

Outputs three separate files:
1. Simplified index JSON (one row per final, just filenames)
2. Detailed metadata JSON (all info about all images)
3. Debug/log text file (clearer formatting)
"""

from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Tuple
import json
import logging
from collections import defaultdict

from ingest.grouper import FinalWithRaws
from ingest.detector import AmbientBracket

logger = logging.getLogger(__name__)


class OutputWriter:
    """Writes ingestion results to multiple output files."""
    
    @staticmethod
    def write_output(
        index_path: Path,
        metadata_path: Path,
        debug_path: Path,
        grouped_finals: List[FinalWithRaws],
        ambient_brackets: Dict[Path, AmbientBracket],
        all_ignored_raws: List[tuple],
        listing_name: str,
        dry_run: bool = False,
    ) -> None:
        """
        Write structured output to three separate files.
        
        Args:
            index_path: Path to simplified index JSON (one row per final)
            metadata_path: Path to detailed metadata JSON (all image info)
            debug_path: Path to debug/log text file
            grouped_finals: List of FinalWithRaws objects
            ambient_brackets: Dict mapping final_path -> AmbientBracket
            all_ignored_raws: List of (path, reason) tuples
            listing_name: Name of listing (e.g., "Columbus")
            dry_run: If True, don't write files
        """
        # Build simplified index (one row per final, just filenames)
        index_data = []
        
        # Build detailed metadata (all info about all images)
        metadata_data = {
            "listing": listing_name,
            "finals": [],
            "raws": [],
            "ignored_raws": [],
        }
        
        # Build debug info
        debug_lines = []
        debug_lines.append("=" * 80)
        debug_lines.append(f"Dataset Ingestion Debug Log - {listing_name}")
        debug_lines.append("=" * 80)
        debug_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        debug_lines.append("")
        
        # Track all RAWs for metadata
        all_raws_map = {}  # path -> exif_data
        
        # Process each final
        for final_with_raws in grouped_finals:
            final_path = final_with_raws.final_path
            ambient_bracket = ambient_brackets.get(final_path)
            
            # Extract stacks with just filenames for index
            ambient_stack_filenames = []
            if ambient_bracket is not None:
                ambient_stack_filenames = [path.name for path in ambient_bracket.raw_paths]
            
            # Extract flash stack (all RAWs not in ambient bracket)
            ambient_paths = set(ambient_bracket.raw_paths) if ambient_bracket else set()
            flash_stack_filenames = [
                path.name
                for path, _ in final_with_raws.assigned_raws
                if path not in ambient_paths
            ]
            
            # Per-entry ignored RAWs (currently none, but structure supports it)
            ignored_raws_filenames = []
            
            # Build simplified index entry
            index_entry = {
                "final_jpg": final_path.name,
                "ambient_stack": ambient_stack_filenames,
                "flash_stack": flash_stack_filenames,
                "lights_on_stack": [],  # Empty for v1 (lights-on manually deleted)
                "ignored_raws": ignored_raws_filenames,
                "listing": listing_name,
            }
            index_data.append(index_entry)
            
            # Build detailed metadata for this final
            final_metadata = {
                "final_jpg": str(final_path),
                "final_jpg_filename": final_path.name,
                "final_time": final_with_raws.final_time.strftime("%Y-%m-%d %H:%M:%S"),
                "ambient_detected": ambient_bracket is not None,
                "ambient_stack": [str(path) for path in (ambient_bracket.raw_paths if ambient_bracket else [])],
                "flash_stack": [str(path) for path, _ in final_with_raws.assigned_raws if path not in ambient_paths],
                "lights_on_stack": [],  # Empty for v1
                "candidate_raw_count": len(final_with_raws.assigned_raws),
            }
            if ambient_bracket is not None:
                final_metadata["ambient_ev_values"] = ambient_bracket.ev_values
            metadata_data["finals"].append(final_metadata)
            
            # Build detailed RAW metadata
            for raw_path, raw_exif in final_with_raws.assigned_raws:
                all_raws_map[raw_path] = raw_exif
                
                raw_metadata = {
                    "file": str(raw_path),
                    "filename": raw_path.name,
                    "time": raw_exif.datetime_original.strftime("%Y-%m-%d %H:%M:%S"),
                    "EV": raw_exif.exposure_compensation,
                    "ISO": raw_exif.iso,
                    "shutter": {
                        "value": raw_exif.shutter_speed_value,
                        "raw_tag": raw_exif.shutter_raw_tag,
                    },
                    "aperture": {
                        "value": raw_exif.aperture_value,
                        "raw_tag": raw_exif.aperture_raw_tag,
                    },
                    "flash": raw_exif.flash,
                    "assigned_to_final": final_path.name,
                    "stack_type": "ambient" if raw_path in ambient_paths else "flash",
                }
                if raw_exif.wb_debug:
                    raw_metadata["wb_debug"] = raw_exif.wb_debug
                metadata_data["raws"].append(raw_metadata)
            
            # Debug info for this final
            debug_lines.append(f"\nFinal: {final_path.name}")
            debug_lines.append(f"  Time: {final_with_raws.final_time.strftime('%Y-%m-%d %H:%M:%S')}")
            debug_lines.append(f"  Candidate RAWs: {len(final_with_raws.assigned_raws)}")
            debug_lines.append(f"  Ambient detected: {ambient_bracket is not None}")
            if ambient_bracket is not None:
                debug_lines.append(f"  Ambient EV values: {ambient_bracket.ev_values}")
                debug_lines.append(f"  Ambient stack: {len(ambient_stack_filenames)} files")
            debug_lines.append(f"  Flash stack: {len(flash_stack_filenames)} files")
        
        # Add ignored RAWs to metadata
        for raw_path, reason in all_ignored_raws:
            metadata_data["ignored_raws"].append({
                "file": str(raw_path),
                "filename": raw_path.name,
                "reason": reason,
            })
        
        # Debug summary
        debug_lines.append("\n" + "=" * 80)
        debug_lines.append("SUMMARY")
        debug_lines.append("=" * 80)
        debug_lines.append(f"Total finals: {len(grouped_finals)}")
        debug_lines.append(f"Total RAWs processed: {len(all_raws_map)}")
        debug_lines.append(f"Ambient brackets detected: {len(ambient_brackets)}")
        debug_lines.append(f"Ignored RAWs: {len(all_ignored_raws)}")
        
        if all_ignored_raws:
            debug_lines.append("\nIgnored RAWs:")
            for raw_path, reason in all_ignored_raws:
                debug_lines.append(f"  {raw_path.name}: {reason}")
        
        debug_lines.append("\n" + "=" * 80)
        debug_lines.append("END OF DEBUG LOG")
        debug_lines.append("=" * 80)
        
        # Write files
        if dry_run:
            logger.info(f"[DRY RUN] Would write:")
            logger.info(f"  Index: {index_path}")
            logger.info(f"  Metadata: {metadata_path}")
            logger.info(f"  Debug: {debug_path}")
            logger.info(f"\n[DRY RUN] Index preview (first entry):")
            if index_data:
                logger.info(json.dumps(index_data[0], indent=2))
        else:
            # Ensure output directories exist
            for path in [index_path, metadata_path, debug_path]:
                path.parent.mkdir(parents=True, exist_ok=True)
            
            # Write simplified index
            with open(index_path, "w") as f:
                json.dump(index_data, f, indent=2)
            logger.info(f"Wrote index to {index_path} ({len(index_data)} entries)")
            
            # Write detailed metadata
            with open(metadata_path, "w") as f:
                json.dump(metadata_data, f, indent=2)
            logger.info(f"Wrote metadata to {metadata_path}")
            
            # Write debug log
            with open(debug_path, "w") as f:
                f.write("\n".join(debug_lines))
            logger.info(f"Wrote debug log to {debug_path}")

