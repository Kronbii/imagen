"""
Utility functions for target preprocessing.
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


def ensure_output_dir(output_path: Path) -> None:
    """
    Ensure output directory exists.
    
    Args:
        output_path: Path to output directory
    """
    output_path.mkdir(parents=True, exist_ok=True)
    logger.debug(f"Ensured output directory exists: {output_path}")


def get_group_id_from_entry(entry: Dict[str, Any], index: int) -> str:
    """
    Generate a deterministic group ID from an entry.
    
    Uses final_jpg filename (without extension) as group_id.
    Falls back to index if final_jpg is missing.
    
    Args:
        entry: Entry from ingestion index
        index: Index of entry in the list
        
    Returns:
        Group ID string
    """
    final_jpg = entry.get("final_jpg")
    if final_jpg:
        # Use filename without extension as group_id
        group_id = Path(final_jpg).stem
        return group_id
    
    # Fallback to index-based ID
    return f"group_{index:04d}"

