"""
Ambient bracket detector module.

Detects all ambient brackets (5 RAWs with specific EV values) per final.
"""

from pathlib import Path
from typing import List, Tuple, Optional
import logging

from ingest.exif_reader import RawExifData
from ingest.grouper import FinalWithRaws

logger = logging.getLogger(__name__)


class AmbientBracket:
    """Container for detected ambient bracket."""
    
    def __init__(self, raw_paths: List[Path], ev_values: List[float]):
        """
        Initialize ambient bracket.
        
        Args:
            raw_paths: List of 5 RAW file paths in chronological order
            ev_values: List of 5 EV values matching the paths
        """
        if len(raw_paths) != 5:
            raise ValueError(f"Ambient bracket must have 5 RAWs, got {len(raw_paths)}")
        if len(ev_values) != 5:
            raise ValueError(f"Ambient bracket must have 5 EV values, got {len(ev_values)}")
        
        self.raw_paths = raw_paths
        self.ev_values = ev_values
    
    def __repr__(self) -> str:
        return f"AmbientBracket(paths={[p.name for p in self.raw_paths]}, EVs={self.ev_values})"


class AmbientDetector:
    """Detects ambient brackets within assigned RAWs."""
    
    def __init__(self, expected_ev_values: List[float]):
        """
        Initialize detector.
        
        Args:
            expected_ev_values: Expected EV values for ambient bracket (e.g., [-6, -3, 0, 3, 6])
        """
        if len(expected_ev_values) != 5:
            raise ValueError(f"Expected 5 EV values, got {len(expected_ev_values)}")
        
        self.expected_ev_values = sorted(expected_ev_values)
        logger.debug(f"Initialized AmbientDetector with EV values: {self.expected_ev_values}")
    
    def detect_ambient_brackets(
        self, final_with_raws: FinalWithRaws
    ) -> List[AmbientBracket]:
        """
        Detect ALL ambient brackets in assigned RAWs.
        
        Finds all valid ambient brackets:
        - Exactly 5 RAWs
        - Same ISO
        - Same aperture
        - ExposureCompensation values exactly match expected_ev_values
        - Shutter speeds may vary (they typically change for EV compensation)
        
        Brackets are non-overlapping (once a bracket is found, those RAWs are excluded
        from further searches).
        
        Args:
            final_with_raws: FinalWithRaws object with assigned RAWs
            
        Returns:
            List of AmbientBracket objects (empty if none found)
        """
        if len(final_with_raws.assigned_raws) < 5:
            logger.debug(
                f"Not enough RAWs for ambient bracket in {final_with_raws.final_path.name}: "
                f"{len(final_with_raws.assigned_raws)} < 5"
            )
            return []
        
        brackets = []
        used_indices = set()
        
        # Try to find all valid brackets
        for start_idx in range(len(final_with_raws.assigned_raws) - 4):
            # Skip if any of these indices are already used
            if any(i in used_indices for i in range(start_idx, start_idx + 5)):
                continue
            
            candidate_raws = final_with_raws.assigned_raws[start_idx : start_idx + 5]
            bracket = self._check_candidate_bracket(candidate_raws)
            
            if bracket is not None:
                brackets.append(bracket)
                # Mark these indices as used
                for i in range(start_idx, start_idx + 5):
                    used_indices.add(i)
                logger.info(
                    f"Found ambient bracket {len(brackets)} for {final_with_raws.final_path.name}: "
                    f"EVs={bracket.ev_values}"
                )
        
        if brackets:
            logger.info(
                f"Found {len(brackets)} ambient bracket(s) for {final_with_raws.final_path.name}"
            )
        else:
            logger.debug(
                f"No ambient bracket found for {final_with_raws.final_path.name}"
            )
        
        return brackets
    
    def detect_ambient_bracket(
        self, final_with_raws: FinalWithRaws
    ) -> Optional[AmbientBracket]:
        """
        Detect first ambient bracket (backward compatibility).
        
        Args:
            final_with_raws: FinalWithRaws object with assigned RAWs
            
        Returns:
            First AmbientBracket if found, None otherwise
        """
        brackets = self.detect_ambient_brackets(final_with_raws)
        return brackets[0] if brackets else None
    
    def _check_candidate_bracket(
        self, candidate_raws: List[Tuple[Path, RawExifData]]
    ) -> Optional[AmbientBracket]:
        """
        Check if candidate RAWs form a valid ambient bracket.
        
        Args:
            candidate_raws: List of 5 (path, exif_data) tuples
            
        Returns:
            AmbientBracket if valid, None otherwise
        """
        if len(candidate_raws) != 5:
            return None
        
        # Extract EXIF data
        exif_data_list = [exif for _, exif in candidate_raws]
        
        # Check all required fields are present
        if any(exif.exposure_compensation is None for exif in exif_data_list):
            return None
        if any(exif.iso is None for exif in exif_data_list):
            return None
        if any(exif.shutter_speed_value is None for exif in exif_data_list):
            return None
        if any(exif.aperture_value is None for exif in exif_data_list):
            return None
        
        # Check all have same ISO
        iso_values = [exif.iso for exif in exif_data_list]
        if len(set(iso_values)) != 1:
            logger.debug(f"Rejecting bracket: ISOs differ: {iso_values}")
            return None
        
        # Check all have same aperture (with small tolerance)
        # Note: Shutter speeds are allowed to vary (they change for EV compensation)
        aperture_values = [exif.aperture_value for exif in exif_data_list]
        if not self._all_equal(aperture_values, tolerance=1e-6):
            logger.debug(
                f"Rejecting bracket: apertures differ: {aperture_values}"
            )
            return None
        
        # Check EV values match expected (exact match required)
        ev_values = [exif.exposure_compensation for exif in exif_data_list]
        ev_values_sorted = sorted(ev_values)
        
        if not self._ev_values_match(ev_values_sorted, self.expected_ev_values):
            logger.debug(
                f"Rejecting bracket: EV values don't match. Got {ev_values_sorted}, expected {self.expected_ev_values}"
            )
            return None
        
        # Log successful detection details
        shutter_values = [exif.shutter_speed_value for exif in exif_data_list]
        logger.debug(
            f"Valid ambient bracket found: EVs={ev_values_sorted}, "
            f"ISO={iso_values[0]}, shutter={shutter_values}, aperture={aperture_values[0]}"
        )
        
        # Extract paths and EV values in chronological order (they should already be sorted)
        raw_paths = [path for path, _ in candidate_raws]
        # Keep EV values in chronological order to match paths
        ev_values_chronological = ev_values
        
        return AmbientBracket(raw_paths=raw_paths, ev_values=ev_values_chronological)
    
    @staticmethod
    def _all_equal(values: List[float], tolerance: float = 1e-6) -> bool:
        """Check if all values are equal within tolerance."""
        if not values:
            return False
        first = values[0]
        return all(abs(v - first) < tolerance for v in values)
    
    @staticmethod
    def _ev_values_match(actual: List[float], expected: List[float]) -> bool:
        """
        Check if EV values match exactly.
        
        Args:
            actual: Sorted list of actual EV values
            expected: Sorted list of expected EV values
            
        Returns:
            True if values match exactly
        """
        if len(actual) != len(expected):
            return False
        
        # Compare with small tolerance for floating point
        tolerance = 0.01  # EV values should match to 0.01
        return all(abs(a - e) < tolerance for a, e in zip(actual, expected))

