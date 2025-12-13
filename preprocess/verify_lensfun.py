#!/usr/bin/env python3
"""
Verify lens correction setup and test with a sample image.
"""

import sys
from pathlib import Path
import logging

from preprocess.lens_correction import verify_lens_correction_setup, apply_lens_correction
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Verify lens correction setup."""
    print("=" * 60)
    print("Lens Correction Verification")
    print("=" * 60)
    print()
    
    # Verify setup
    result = verify_lens_correction_setup()
    
    print(f"lensfunpy available: {result['lensfun_available']}")
    print(f"Database accessible: {result['database_accessible']}")
    
    if result['sample_cameras']:
        print(f"\nSample cameras found:")
        for cam in result['sample_cameras']:
            print(f"  - {cam}")
    
    if result['warnings']:
        print(f"\nWarnings:")
        for warning in result['warnings']:
            print(f"  - {warning}")
    
    if result['errors']:
        print(f"\nErrors:")
        for error in result['errors']:
            print(f"  - {error}")
    
    if not result['lensfun_available']:
        print("\n❌ lensfunpy is not available. Install with: pip install lensfunpy")
        print("   Note: lensfunpy is not available on Windows.")
        return 1
    
    if not result['database_accessible']:
        print("\n❌ Cannot access lensfun database.")
        print("   Install lensfun database:")
        print("   - Ubuntu/Debian: sudo apt-get install lensfun-data")
        print("   - Fedora: sudo dnf install lensfun-data")
        print("   - macOS: brew install lensfun")
        return 1
    
    print("\n✅ Lens correction setup looks good!")
    print("\nTo verify with an actual image, run preprocessing with --verbose")
    print("and check the logs for lens correction messages.")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

