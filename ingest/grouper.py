"""
Time-based grouper module.

Assigns RAW files to final JPGs using midpoint time windows.
"""

from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import logging

from ingest.exif_reader import RawExifData, JpgExifData

logger = logging.getLogger(__name__)


class FinalWithRaws:
    """Container for a final JPG with its assigned RAWs."""
    
    def __init__(
        self,
        final_path: Path,
        final_time: datetime,
        assigned_raws: List[Tuple[Path, RawExifData]],
    ):
        self.final_path = final_path
        self.final_time = final_time
        self.assigned_raws = assigned_raws  # List of (path, exif_data) tuples
    
    def __repr__(self) -> str:
        return (
            f"FinalWithRaws(final={self.final_path.name}, "
            f"time={self.final_time}, raws={len(self.assigned_raws)})"
        )


class Grouper:
    """Groups RAW files to final JPGs by time windows."""
    
    @staticmethod
    def group_raws_to_finals(
        finals: List[Tuple[Path, JpgExifData]],
        raws: List[Tuple[Path, RawExifData]],
    ) -> Tuple[List[FinalWithRaws], List[Tuple[Path, str]]]:
        """
        Assign RAWs to finals using midpoint time windows.
        
        Args:
            finals: List of (path, exif_data) tuples, must be sorted by time
            raws: List of (path, exif_data) tuples, must be sorted by time
            
        Returns:
            Tuple of (grouped_finals, ignored_raws)
            - grouped_finals: List of FinalWithRaws with assigned RAWs
            - ignored_raws: List of (path, reason) tuples for RAWs outside windows
        """
        if not finals:
            logger.warning("No final JPGs found, all RAWs will be ignored")
            ignored = [(path, "no_final_jpgs") for path, _ in raws]
            return [], ignored
        
        # Sort finals by time (should already be sorted, but ensure)
        finals_sorted = sorted(finals, key=lambda x: x[1].datetime_original)
        
        # Sort RAWs by time (should already be sorted, but ensure)
        raws_sorted = sorted(raws, key=lambda x: x[1].datetime_original)
        
        grouped_finals = []
        ignored_raws = []
        
        # Calculate time windows for each final
        for i, (final_path, final_exif) in enumerate(finals_sorted):
            # Calculate window start (midpoint with previous final, or -infinity)
            if i > 0:
                prev_time = finals_sorted[i - 1][1].datetime_original
                window_start = prev_time + (final_exif.datetime_original - prev_time) / 2
            else:
                window_start = None  # No previous final, window starts at -infinity
            
            # Calculate window end (midpoint with next final, or +infinity)
            if i < len(finals_sorted) - 1:
                next_time = finals_sorted[i + 1][1].datetime_original
                window_end = final_exif.datetime_original + (next_time - final_exif.datetime_original) / 2
            else:
                window_end = None  # No next final, window ends at +infinity
            
            # Assign RAWs within this window (half-open interval [start, end))
            # This ensures RAWs exactly at midpoint boundaries belong to only one window
            assigned_raws = []
            for raw_path, raw_exif in raws_sorted:
                raw_time = raw_exif.datetime_original
                
                # Check if RAW falls within window [window_start, window_end)
                in_window = True
                if window_start is not None and raw_time < window_start:
                    in_window = False
                if window_end is not None and raw_time >= window_end:
                    in_window = False
                
                if in_window:
                    assigned_raws.append((raw_path, raw_exif))
            
            grouped_finals.append(
                FinalWithRaws(
                    final_path=final_path,
                    final_time=final_exif.datetime_original,
                    assigned_raws=assigned_raws,
                )
            )
        
        # Find RAWs that weren't assigned to any final
        assigned_raw_paths = {
            path for final in grouped_finals for path, _ in final.assigned_raws
        }
        for raw_path, _ in raws_sorted:
            if raw_path not in assigned_raw_paths:
                ignored_raws.append((raw_path, "outside_time_window"))
        
        logger.info(
            f"Grouped {len(raws)} RAWs to {len(finals)} finals: "
            f"{len(assigned_raw_paths)} assigned, {len(ignored_raws)} ignored"
        )
        
        return grouped_finals, ignored_raws

