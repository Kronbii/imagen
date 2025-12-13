"""
Preprocessing module for converting RAW files to ML-ready 16-bit linear PNGs.

This module implements STAGE 2 of the data pipeline:
- Input: JSON metadata from ingest stage
- Output: 16-bit linear PNGs + preprocessing manifest
"""

from preprocess.preprocess import preprocess_from_json

__all__ = ["preprocess_from_json"]

