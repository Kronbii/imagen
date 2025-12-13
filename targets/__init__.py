"""
Stage 3: Final JPEG Target Preprocessing Module

Converts final human-edited JPEGs into linear ML targets.
"""

from .targets import process_targets_from_ingest

__all__ = ["process_targets_from_ingest"]

