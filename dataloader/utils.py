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
    
    Uses explicit group_id when present, otherwise falls back to final_jpg stem.
    
    Args:
        entry: Entry from ingestion index
        
    Returns:
        Group ID string
    """
    explicit_group_id = entry.get("group_id")
    if explicit_group_id:
        return str(explicit_group_id)

    final_jpg = entry.get("final_jpg")
    if final_jpg:
        return Path(final_jpg).stem
    
    raise ValueError(f"Entry missing 'final_jpg' field: {entry}")


def sort_groups_deterministically(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sort groups deterministically by group_id.
    
    Args:
        entries: List of group entries
        
    Returns:
        Sorted list of entries
    """
    def _sort_key(entry: Dict[str, Any]) -> str:
        try:
            return get_group_id_from_entry(entry)
        except ValueError:
            return str(entry.get("final_jpg", ""))

    return sorted(entries, key=_sort_key)


def get_set_names() -> List[str]:
    """
    Get list of set names in order.
    
    Returns:
        List of set names: ["ambient", "flash", "lights_on"]
    """
    return ["ambient", "flash", "lights_on"]

