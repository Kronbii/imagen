"""
Utility functions for data loading.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


def load_ingest_index(ingest_index_path: Path) -> List[Dict[str, Any]]:
    """
    Load ingestion index JSON.
    
    Args:
        ingest_index_path: Path to ingestion index JSON file
        
    Returns:
        List of group entries from the ingestion index
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        json.JSONDecodeError: If the file is not valid JSON
    """
    if not ingest_index_path.exists():
        raise FileNotFoundError(f"Ingestion index not found: {ingest_index_path}")
    
    with open(ingest_index_path, "r") as f:
        data = json.load(f)
    
    if not isinstance(data, list):
        raise ValueError(f"Ingestion index must be a list, got {type(data)}")
    
    logger.info(f"Loaded {len(data)} groups from ingestion index")
    return data


def get_group_id_from_entry(entry: Dict[str, Any]) -> str:
    """
    Extract group ID from ingestion index entry.
    
    Uses final_jpg filename (without extension) as group_id.
    
    Args:
        entry: Entry from ingestion index
        
    Returns:
        Group ID string
    """
    final_jpg = entry.get("final_jpg")
    if final_jpg:
        # Use filename without extension as group_id
        group_id = Path(final_jpg).stem
        return group_id
    
    raise ValueError(f"Entry missing 'final_jpg' field: {entry}")


def sort_groups_deterministically(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sort groups deterministically by group_id.
    
    Args:
        entries: List of group entries
        
    Returns:
        Sorted list of entries
    """
    # Sort by final_jpg (which determines group_id)
    return sorted(entries, key=lambda e: e.get("final_jpg", ""))


def get_set_names() -> List[str]:
    """
    Get list of set names in order.
    
    Returns:
        List of set names: ["ambient", "flash", "lights_on"]
    """
    return ["ambient", "flash", "lights_on"]

