"""
Configuration loader for dataset ingestion module.

Loads and validates configuration from YAML files.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)


class Config:
    """Configuration container with validation."""
    
    def __init__(self, config_dict: Dict[str, Any]):
        """Initialize configuration from dictionary."""
        self.root_dir = Path(config_dict["root_dir"]).resolve()
        self.listing_folder_name = config_dict["listing_folder_name"]
        self.raw_extensions = [ext.lower() for ext in config_dict["raw_extensions"]]
        self.final_extensions = [ext.lower() for ext in config_dict["final_extensions"]]
        self.extras_folder_names = [
            name.lower() for name in config_dict.get("extras_folder_names", ["extras"])
        ]
        self.ambient_ev_values = config_dict["ambient_ev_values"]
        # Support both old single output_path and new three-file format
        if "output_path" in config_dict:
            # Legacy format - use single path for index, derive others
            base_path = Path(config_dict["output_path"]).resolve()
            self.index_path = base_path
            self.metadata_path = base_path.parent / (base_path.stem + "_metadata.json")
            self.debug_path = base_path.parent / (base_path.stem + "_debug.txt")
        else:
            # New format - three separate paths
            self.index_path = Path(config_dict["index_path"]).resolve()
            self.metadata_path = Path(config_dict["metadata_path"]).resolve()
            self.debug_path = Path(config_dict["debug_path"]).resolve()
        self.verbose = config_dict.get("verbose", False)
        self.dry_run = config_dict.get("dry_run", False)
        
        self._validate()
    
    def _validate(self) -> None:
        """Validate configuration values."""
        if not self.root_dir.exists():
            raise ValueError(f"root_dir does not exist: {self.root_dir}")
        
        listing_path = self.root_dir / self.listing_folder_name
        if not listing_path.exists():
            raise ValueError(
                f"listing_folder_name '{self.listing_folder_name}' not found in {self.root_dir}"
            )
        
        if len(self.ambient_ev_values) != 5:
            raise ValueError(
                f"ambient_ev_values must have exactly 5 values, got {len(self.ambient_ev_values)}"
            )
        
        if set(self.ambient_ev_values) != {-6, -3, 0, 3, 6}:
            raise ValueError(
                f"ambient_ev_values must be exactly [-6, -3, 0, 3, 6], got {self.ambient_ev_values}"
            )
        
        if not all(ext.startswith(".") for ext in self.raw_extensions):
            raise ValueError("raw_extensions must start with '.'")
        
        if not all(ext.startswith(".") for ext in self.final_extensions):
            raise ValueError("final_extensions must start with '.'")


def load_config(config_path: Path) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Config object with validated settings
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config validation fails
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)
    
    if config_dict is None:
        raise ValueError(f"Config file is empty or invalid: {config_path}")
    
    logger.info(f"Loaded configuration from {config_path}")
    return Config(config_dict)

