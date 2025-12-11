#!/usr/bin/env python3
"""
Batch RAW Image Preprocessing Script

Processes all RAW files in the data directory structure and saves them
to a preprocessed_data directory with the same structure.

- Processes all .ARW, .arw, .DNG, .dng files using raw_preprocess.py
- Copies all .png, .PNG, .jpg, .JPG files (final images) without processing
- Maintains the exact directory structure
"""

import argparse
import sys
from pathlib import Path
import shutil
from tqdm import tqdm

# Import preprocessing functions from raw_preprocess.py
from raw_preprocess import process_raw


def find_raw_files(data_dir: Path) -> list[tuple[Path, Path]]:
    """
    Find all RAW files and their target paths.
    
    Args:
        data_dir: Root data directory
        
    Returns:
        List of (source_path, target_path) tuples
    """
    raw_extensions = {'.arw', '.ARW', '.dng', '.DNG', '.cr2', '.CR2', '.nef', '.NEF'}
    raw_files = []
    
    for raw_path in data_dir.rglob('*'):
        if raw_path.is_file() and raw_path.suffix in raw_extensions:
            # Calculate relative path from data_dir
            rel_path = raw_path.relative_to(data_dir)
            raw_files.append((raw_path, rel_path))
    
    return raw_files


def find_image_files(data_dir: Path) -> list[tuple[Path, Path]]:
    """
    Find all image files (PNG, JPG) to copy.
    
    Args:
        data_dir: Root data directory
        
    Returns:
        List of (source_path, rel_path) tuples
    """
    image_extensions = {'.png', '.PNG', '.jpg', '.JPG', '.jpeg', '.JPEG'}
    image_files = []
    
    for img_path in data_dir.rglob('*'):
        if img_path.is_file() and img_path.suffix in image_extensions:
            # Skip if it's already a preprocessed linear PNG (we'll process the RAW)
            if '_linear' in img_path.stem:
                continue
            rel_path = img_path.relative_to(data_dir)
            image_files.append((img_path, rel_path))
    
    return image_files


def process_raw_file(
    source_path: Path,
    output_path: Path,
    ev: float = 0.0,
    verbose: bool = False
) -> bool:
    """
    Process a single RAW file.
    
    Args:
        source_path: Source RAW file path
        output_path: Full output PNG path
        ev: Exposure adjustment
        verbose: Print progress
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Process the RAW file
        process_raw(
            input_path=str(source_path),
            output_path=str(output_path),
            ev=ev,
            verbose=verbose
        )
        return True
    except Exception as e:
        print(f"\nError processing {source_path}: {e}")
        return False


def copy_image_file(source_path: Path, target_path: Path) -> bool:
    """
    Copy an image file.
    
    Args:
        source_path: Source image path
        target_path: Target image path
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Ensure target directory exists
        target_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Copy the file
        shutil.copy2(source_path, target_path)
        return True
    except Exception as e:
        print(f"\nError copying {source_path}: {e}")
        return False


def batch_preprocess(
    data_dir: Path,
    output_dir: Path,
    ev: float = 0.0,
    skip_existing: bool = True,
    verbose: bool = False
):
    """
    Batch process all RAW files and copy images.
    
    Args:
        data_dir: Root data directory
        output_dir: Output directory for preprocessed data
        ev: Exposure adjustment for RAW files
        skip_existing: Skip files that already exist in output
        verbose: Print detailed progress
    """
    print(f"Scanning {data_dir} for RAW files and images...")
    
    # Find all files
    raw_files = find_raw_files(data_dir)
    image_files = find_image_files(data_dir)
    
    print(f"Found {len(raw_files)} RAW files to process")
    print(f"Found {len(image_files)} image files to copy")
    
    if len(raw_files) == 0 and len(image_files) == 0:
        print("No files found to process!")
        return
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process RAW files
    if raw_files:
        print(f"\nProcessing RAW files...")
        success_count = 0
        skip_count = 0
        
        for source_path, rel_path in tqdm(raw_files, desc="Processing RAW"):
            # Calculate output path (same location, .png extension)
            output_png = output_dir / rel_path.with_suffix('.png')
            
            # Check if already exists
            if skip_existing and output_png.exists():
                skip_count += 1
                if verbose:
                    print(f"Skipping (exists): {rel_path}")
                continue
            
            # Ensure target directory exists
            output_png.parent.mkdir(parents=True, exist_ok=True)
            
            # Process
            if process_raw_file(source_path, output_png, ev=ev, verbose=verbose):
                success_count += 1
            else:
                print(f"Failed: {rel_path}")
        
        print(f"\nRAW Processing: {success_count} succeeded, {skip_count} skipped")
    
    # Copy image files
    if image_files:
        print(f"\nCopying image files...")
        success_count = 0
        skip_count = 0
        
        for source_path, rel_path in tqdm(image_files, desc="Copying images"):
            target_path = output_dir / rel_path
            
            # Check if already exists
            if skip_existing and target_path.exists():
                skip_count += 1
                if verbose:
                    print(f"Skipping (exists): {rel_path}")
                continue
            
            # Copy
            if copy_image_file(source_path, target_path):
                success_count += 1
            else:
                print(f"Failed: {rel_path}")
        
        print(f"\nImage Copying: {success_count} succeeded, {skip_count} skipped")
    
    print(f"\nDone! Preprocessed data saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch preprocess RAW images and copy final images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python batch_preprocess_raw.py data/ preprocessed_data/
  python batch_preprocess_raw.py data/ preprocessed_data/ --ev +0.5
  python batch_preprocess_raw.py data/ preprocessed_data/ --no-skip-existing
  python batch_preprocess_raw.py data/ preprocessed_data/ --verbose
        """
    )
    parser.add_argument(
        "data_dir",
        type=Path,
        help="Root data directory containing RAW files"
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Output directory for preprocessed data"
    )
    parser.add_argument(
        "--ev",
        type=float,
        default=0.0,
        help="Exposure adjustment in EV stops for RAW files (default: 0)"
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Reprocess files even if they already exist"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print detailed progress for each file"
    )
    
    args = parser.parse_args()
    
    # Validate input directory
    if not args.data_dir.exists():
        print(f"Error: Data directory does not exist: {args.data_dir}")
        sys.exit(1)
    
    if not args.data_dir.is_dir():
        print(f"Error: Not a directory: {args.data_dir}")
        sys.exit(1)
    
    # Run batch preprocessing
    batch_preprocess(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        ev=args.ev,
        skip_existing=not args.no_skip_existing,
        verbose=args.verbose
    )


if __name__ == "__main__":
    main()

