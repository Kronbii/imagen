"""
Utility functions for preprocessing module.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import logging

logger = logging.getLogger(__name__)


def load_ingest_json(json_path: Path) -> Dict[str, Any]:
    """
    Load and parse ingest JSON file.
    
    Supports both old format (dict with "finals" and "raws") and new format (list of entries).
    
    Args:
        json_path: Path to ingest JSON file
        
    Returns:
        Parsed JSON data (dict or list)
        
    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If JSON is invalid
    """
    if not json_path.exists():
        raise FileNotFoundError(f"Ingest JSON not found: {json_path}")
    
    with open(json_path, "r") as f:
        data = json.load(f)
    
    return data


def transform_ingest_to_groups(
    ingest_data: Any, 
    metadata_json_path: Optional[Path] = None,
    config: Optional[Dict[str, Any]] = None
) -> Dict[str, Dict[str, Any]]:
    """
    Transform ingest JSON format into group-based structure.
    
    Supports both formats:
    1. Old format: dict with "finals" and "raws" keys
    2. New format: list of entries with filenames
    
    We transform this into:
    - group_id -> {
        sets: {
            ambient: [raw_paths with metadata],
            flash: [raw_paths with metadata],
            lights_on: [raw_paths with metadata]
        }
    }
    
    Args:
        ingest_data: Parsed ingest JSON (dict or list)
        metadata_json_path: Optional path to metadata JSON for full paths and detailed metadata
        
    Returns:
        Dictionary mapping group_id to group data with sets
    """
    groups = {}
    
    # Try to load metadata file for detailed info (full paths, RAW metadata)
    raws_map = {}
    metadata_finals = []
    
    if metadata_json_path and metadata_json_path.exists():
        try:
            with open(metadata_json_path, "r") as f:
                metadata = json.load(f)
            # Build raws map from metadata
            for raw_meta in metadata.get("raws", []):
                raw_path = Path(raw_meta["file"])
                raws_map[raw_path] = raw_meta
            metadata_finals = metadata.get("finals", [])
            logger.info(f"Loaded metadata from {metadata_json_path}: {len(raws_map)} RAWs, {len(metadata_finals)} finals")
        except Exception as e:
            logger.warning(f"Could not load metadata file {metadata_json_path}: {e}")
    
    # Determine format and process accordingly
    if isinstance(ingest_data, list):
        # New format: list of entries
        logger.info("Detected new list format for ingestion index")
        
        # Get listing name from first entry
        listing_name = ingest_data[0].get("listing", "Columbus") if ingest_data else "Columbus"
        
        # Try to find listing folder
        listing_path = None
        
        # First, try using config if available
        if config:
            root_dir = config.get("root_dir")
            listing_folder_name = config.get("listing_folder_name")
            if root_dir and listing_folder_name:
                candidate = Path(root_dir) / listing_folder_name
                if candidate.exists():
                    listing_path = candidate.resolve()
                    logger.info(f"Found listing folder from config: {listing_path}")
        
        # If not found, try common locations
        if listing_path is None:
            possible_listing_paths = [
                Path(".") / listing_name,  # Current dir
                Path("..") / listing_name,  # Parent dir
                Path("/home/kronbii/repos/imagen") / listing_name,  # Absolute
            ]
            for possible_path in possible_listing_paths:
                if possible_path.exists() and possible_path.is_dir():
                    listing_path = possible_path.resolve()
                    logger.info(f"Found listing folder: {listing_path}")
                    break
        
        if listing_path is None:
            raise ValueError(
                f"Could not find listing folder '{listing_name}'. "
                f"Please ensure it exists or provide root_dir and listing_folder_name in config."
            )
        
        # Process each entry
        for entry in ingest_data:
            # Use final JPG filename (without extension) as group_id
            final_filename = entry["final_jpg"]
            group_id = Path(final_filename).stem
            
            # Try to find final_meta in metadata for additional info
            final_meta = None
            for mf in metadata_finals:
                if mf.get("final_jpg_filename") == final_filename:
                    final_meta = mf
                    break
            
            # Initialize group if not exists
            if group_id not in groups:
                groups[group_id] = {
                    "group_id": group_id,
                    "final_jpg": str(listing_path / final_filename) if (listing_path / final_filename).exists() else final_filename,
                    "final_time": final_meta.get("final_time") if final_meta else None,
                    "sets": {
                        "ambient": [],
                        "flash": [],
                        "lights_on": []
                    }
                }
            
            # Helper to add files to a set
            def add_files_to_set(set_name: str, filenames: List[str]):
                for filename in filenames:
                    # Try full path first (from metadata), then construct from listing
                    raw_path = None
                    raw_metadata = None
                    
                    # Check if we have full path in metadata
                    for mf in metadata_finals:
                        for stack_type in ["ambient_stack", "flash_stack", "lights_on_stack"]:
                            for full_path_str in mf.get(stack_type, []):
                                if Path(full_path_str).name == filename:
                                    raw_path = Path(full_path_str)
                                    if raw_path in raws_map:
                                        raw_metadata = raws_map[raw_path]
                                    break
                            if raw_path:
                                break
                        if raw_path:
                            break
                    
                    # If not found, construct path from listing folder
                    if raw_path is None:
                        raw_path = listing_path / filename
                    
                    # Create minimal metadata if not available
                    if raw_metadata is None:
                        raw_metadata = {
                            "file": str(raw_path),
                            "filename": filename,
                            "EV": None,  # Will be read from EXIF during processing
                            "ISO": None,
                            "shutter": {"value": None},
                            "aperture": {"value": None},
                        }
                    
                    groups[group_id]["sets"][set_name].append({
                        "path": raw_path,
                        "metadata": raw_metadata
                    })
            
            # Add stacks
            add_files_to_set("ambient", entry.get("ambient_stack", []))
            add_files_to_set("flash", entry.get("flash_stack", []))
            add_files_to_set("lights_on", entry.get("lights_on_stack", []))
            
    elif isinstance(ingest_data, dict):
        # Old format: dict with "finals" and "raws"
        logger.info("Detected old dict format for ingestion index")
        
        # Build a map of raw_path -> raw_metadata for quick lookup
        for raw_meta in ingest_data.get("raws", []):
            raw_path = Path(raw_meta["file"])
            raws_map[raw_path] = raw_meta
        
        # Process each final to create a group
        for final_meta in ingest_data.get("finals", []):
            # Use final JPG filename (without extension) as group_id
            final_filename = final_meta["final_jpg_filename"]
            group_id = Path(final_filename).stem
            
            # Initialize group if not exists
            if group_id not in groups:
                groups[group_id] = {
                    "group_id": group_id,
                    "final_jpg": final_meta.get("final_jpg"),
                    "final_time": final_meta.get("final_time"),
                    "sets": {
                        "ambient": [],
                        "flash": [],
                        "lights_on": []
                    }
                }
            
            # Add ambient stack
            ambient_paths = final_meta.get("ambient_stack", [])
            for raw_path_str in ambient_paths:
                raw_path = Path(raw_path_str)
                if raw_path in raws_map:
                    groups[group_id]["sets"]["ambient"].append({
                        "path": raw_path,
                        "metadata": raws_map[raw_path]
                    })
            
            # Add flash stack
            flash_paths = final_meta.get("flash_stack", [])
            for raw_path_str in flash_paths:
                raw_path = Path(raw_path_str)
                if raw_path in raws_map:
                    groups[group_id]["sets"]["flash"].append({
                        "path": raw_path,
                        "metadata": raws_map[raw_path]
                    })
            
            # Add lights-on stack
            lights_on_paths = final_meta.get("lights_on_stack", [])
            for raw_path_str in lights_on_paths:
                raw_path = Path(raw_path_str)
                if raw_path in raws_map:
                    groups[group_id]["sets"]["lights_on"].append({
                        "path": raw_path,
                        "metadata": raws_map[raw_path]
                    })
    else:
        raise ValueError(f"Unexpected ingest data format: {type(ingest_data)}")
    
    # Sort sets within each group for determinism
    for group in groups.values():
        for set_name in ["ambient", "flash", "lights_on"]:
            group["sets"][set_name].sort(key=lambda x: str(x["path"]))
    
    # Sort groups by group_id for determinism
    sorted_groups = dict(sorted(groups.items()))
    
    num_finals = len(ingest_data) if isinstance(ingest_data, list) else len(ingest_data.get("finals", []))
    logger.info(f"Transformed {num_finals} finals into {len(sorted_groups)} groups")
    
    return sorted_groups


def ensure_output_dir(output_path: Path) -> None:
    """
    Ensure output directory exists.
    
    Args:
        output_path: Path to output directory
    """
    output_path.mkdir(parents=True, exist_ok=True)

