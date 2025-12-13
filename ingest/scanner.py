"""
File scanner module for discovering RAW and final JPG files.

Scans the listing folder, ignoring extras directories.
"""

from pathlib import Path
from typing import List, Tuple, Set
import logging

logger = logging.getLogger(__name__)


class FileScanner:
    """Scans directory for RAW and final image files."""
    
    def __init__(
        self,
        listing_path: Path,
        raw_extensions: List[str],
        final_extensions: List[str],
        extras_folder_names: List[str],
    ):
        """
        Initialize scanner.
        
        Args:
            listing_path: Path to listing folder (e.g., Columbus/)
            raw_extensions: List of RAW extensions (lowercase, with dot)
            final_extensions: List of final image extensions (lowercase, with dot)
            extras_folder_names: List of folder names to ignore (lowercase)
        """
        self.listing_path = listing_path
        self.raw_extensions = raw_extensions
        self.final_extensions = final_extensions
        self.extras_folder_names = set(extras_folder_names)
    
    def scan(self) -> Tuple[List[Path], List[Path]]:
        """
        Scan listing folder for RAW and final files.
        
        Returns:
            Tuple of (raw_files, final_files) with absolute paths
            
        Raises:
            ValueError: If listing_path doesn't exist
        """
        if not self.listing_path.exists():
            raise ValueError(f"Listing path does not exist: {self.listing_path}")
        
        raw_files = []
        final_files = []
        
        # Get all files recursively, but skip extras folders
        for file_path in self.listing_path.rglob("*"):
            if not file_path.is_file():
                continue
            
            # Check if file is in an extras folder
            if self._is_in_extras_folder(file_path):
                continue
            
            ext = file_path.suffix.lower()
            
            if ext in self.raw_extensions:
                raw_files.append(file_path.resolve())
            elif ext in self.final_extensions:
                final_files.append(file_path.resolve())
        
        logger.info(
            f"Scanned {self.listing_path}: found {len(raw_files)} RAWs, {len(final_files)} finals"
        )
        
        return raw_files, final_files
    
    def _is_in_extras_folder(self, file_path: Path) -> bool:
        """
        Check if file is inside an extras folder.
        
        Args:
            file_path: Path to check
            
        Returns:
            True if file is in an extras folder
        """
        # Check all parent directories
        for parent in file_path.parents:
            if parent.name.lower() in self.extras_folder_names:
                return True
        return False

