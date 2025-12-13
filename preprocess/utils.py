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
    
    Args:
        json_path: Path to ingest JSON file
        
    Returns:
        Parsed JSON dictionary
        
    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If JSON is invalid
    """
    if not json_path.exists():
        raise FileNotFoundError(f"Ingest JSON not found: {json_path}")
    
    with open(json_path, "r") as f:
        data = json.load(f)
    
    return data


def transform_ingest_to_groups(ingest_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Transform ingest JSON format into group-based structure.
    
    The ingest JSON has:
    - finals: array of final metadata
    - raws: array of raw metadata
    
    We transform this into:
    - group_id -> {
        sets: {
            ambient: [raw_paths with metadata],
            flash: [raw_paths with metadata],
            lights_on: [raw_paths with metadata]
        }
    }
    
    Args:
        ingest_data: Parsed ingest JSON
        
    Returns:
        Dictionary mapping group_id to group data with sets
    """
    groups = {}
    
    # Build a map of raw_path -> raw_metadata for quick lookup
    raws_map = {}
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
    
    # Sort sets within each group for determinism
    for group in groups.values():
        for set_name in ["ambient", "flash", "lights_on"]:
            group["sets"][set_name].sort(key=lambda x: str(x["path"]))
    
    # Sort groups by group_id for determinism
    sorted_groups = dict(sorted(groups.items()))
    
    logger.info(f"Transformed {len(ingest_data.get('finals', []))} finals into {len(sorted_groups)} groups")
    
    return sorted_groups


def ensure_output_dir(output_path: Path) -> None:
    """
    Ensure output directory exists.
    
    Args:
        output_path: Path to output directory
    """
    output_path.mkdir(parents=True, exist_ok=True)

