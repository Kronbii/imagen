#!/usr/bin/env python3
"""
Batch inference tool for processing multiple rooms/listings.

Usage:
    python tools/batch_infer.py \
      --root-input-dir /path/to/dataset_inference \
      --root-output-dir /path/to/output \
      --checkpoint path/to/model_epoch_150.pt \
      --pattern "*.png"
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.api import run_inference

# Try to import tqdm for progress bar
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    # Dummy tqdm
    def tqdm(iterable, *args, **kwargs):
        return iterable


def find_room_folders(
    root_dir: Path,
    pattern: Optional[str] = None,
) -> List[Path]:
    """
    Recursively find folders containing image files.
    
    Args:
        root_dir: Root directory to search
        pattern: Optional glob pattern for image files (e.g., "*.png")
        
    Returns:
        List of folder paths containing images
    """
    if pattern is None:
        pattern = "*.png"
    
    image_extensions = {'.png', '.tiff', '.tif', '.jpg', '.jpeg'}
    room_folders = []
    
    # Walk through directory tree
    for folder in root_dir.rglob('*'):
        if not folder.is_dir():
            continue
        
        # Check if folder contains image files
        has_images = False
        for ext in image_extensions:
            if list(folder.glob(f'*{ext}')) or list(folder.glob(f'*{ext.upper()}')):
                has_images = True
                break
        
        if has_images:
            # Check if this is a leaf folder (no subdirectories with images)
            has_subdirs_with_images = False
            for subdir in folder.iterdir():
                if subdir.is_dir():
                    for ext in image_extensions:
                        if list(subdir.glob(f'*{ext}')) or list(subdir.glob(f'*{ext.upper()}')):
                            has_subdirs_with_images = True
                            break
                    if has_subdirs_with_images:
                        break
            
            if not has_subdirs_with_images:
                room_folders.append(folder)
    
    return sorted(room_folders)


def main():
    parser = argparse.ArgumentParser(
        description='Run batch inference on multiple folders'
    )
    parser.add_argument(
        '--root-input-dir', type=str, required=True,
        help='Root input directory containing room folders'
    )
    parser.add_argument(
        '--root-output-dir', type=str, required=True,
        help='Root output directory for results'
    )
    parser.add_argument(
        '--checkpoint', type=str, required=True,
        help='Path to model checkpoint (.pt file)'
    )
    parser.add_argument(
        '--config', type=str, default=None,
        help='Optional path to config.yaml'
    )
    parser.add_argument(
        '--device', type=str, default=None,
        help='Device override (cuda, cpu, cuda:0, etc.)'
    )
    parser.add_argument(
        '--pattern', type=str, default=None,
        help='Optional glob pattern for image files (e.g., "*.png")'
    )
    parser.add_argument(
        '--skip-existing', action='store_true',
        help='Skip folders that already have output files'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    root_input = Path(args.root_input_dir)
    if not root_input.exists():
        print(f"Error: Root input directory not found: {args.root_input_dir}")
        sys.exit(1)
    
    root_output = Path(args.root_output_dir)
    root_output.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    
    # Find all room folders
    print(f"Scanning for room folders in: {root_input}")
    room_folders = find_room_folders(root_input, args.pattern)
    print(f"Found {len(room_folders)} room folders")
    print()
    
    if len(room_folders) == 0:
        print("No room folders found. Exiting.")
        sys.exit(0)
    
    # Process each folder
    successful = 0
    failed = 0
    
    for room_folder in tqdm(room_folders, desc="Processing rooms"):
        # Create corresponding output folder
        # Preserve relative path structure
        rel_path = room_folder.relative_to(root_input)
        output_folder = root_output / rel_path
        
        # Skip if output exists and skip-existing flag is set
        if args.skip_existing:
            if (output_folder / "final_16bit.png").exists():
                print(f"Skipping {room_folder.name} (output exists)")
                continue
        
        try:
            # Run inference
            result = run_inference(
                model_checkpoint=str(checkpoint_path),
                input_dir=str(room_folder),
                output_dir=str(output_folder),
                config_path=args.config,
                device=args.device,
            )
            
            successful += 1
            print(f"✓ {room_folder.name}: {result['n_ambient_loaded']} ambient, "
                  f"{result['n_flash_loaded']} flash")
            
        except Exception as e:
            failed += 1
            print(f"✗ {room_folder.name}: Error - {e}")
            if args.skip_existing:
                continue
            else:
                # Optionally continue or stop
                pass
    
    # Summary
    print()
    print("=" * 60)
    print(f"Batch inference complete!")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Total: {len(room_folders)}")
    print("=" * 60)


if __name__ == '__main__':
    main()

