#!/usr/bin/env python3
"""
Transform Preprocessed Data to Structured Training Format

Transforms:
  preprocessed-data/
    collection/
      listing/
        ev-6.png, ev-3.png, ..., flash_01.png, ..., target.png

Into:
  structured-data/
    train/
      scene_XXX/
        ambient/
          ev-6.png, ev-3.png, ev+0.png, ev+3.png, ev+6.png
        flash/
          flash_01.png, flash_02.png, ...
        target.png
    val/
      scene_YYY/
        ...
"""

import argparse
import shutil
from pathlib import Path
from typing import List, Tuple
import random


def find_all_listings(preprocessed_dir: Path) -> List[Tuple[str, Path]]:
    """
    Find all listing directories in preprocessed data.
    
    Args:
        preprocessed_dir: Root directory with preprocessed images
        
    Returns:
        List of (collection_name, listing_dir) tuples
    """
    listings = []
    
    # Navigate: collection/listing/
    for collection_dir in preprocessed_dir.iterdir():
        if not collection_dir.is_dir():
            continue
        
        collection_name = collection_dir.name
        
        for listing_dir in collection_dir.iterdir():
            if listing_dir.is_dir():
                # Check if it has images
                has_images = any(
                    f.is_file() and f.suffix.lower() in {'.png', '.jpg', '.jpeg'}
                    for f in listing_dir.iterdir()
                )
                if has_images:
                    listings.append((collection_name, listing_dir))
    
    return listings


def organize_listing_to_scene(
    source_listing_dir: Path,
    target_scene_dir: Path,
) -> None:
    """
    Organize a single listing directory into structured scene format.
    
    Args:
        source_listing_dir: Source listing directory with images
        target_scene_dir: Target scene directory (will create ambient/ and flash/ subdirs)
    """
    target_scene_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    ambient_dir = target_scene_dir / "ambient"
    flash_dir = target_scene_dir / "flash"
    ambient_dir.mkdir(exist_ok=True)
    flash_dir.mkdir(exist_ok=True)
    
    # Find all images
    image_files = [
        f for f in source_listing_dir.iterdir()
        if f.is_file() and f.suffix.lower() in {'.png', '.jpg', '.jpeg'}
    ]
    
    # Organize images
    for img in image_files:
        name_lower = img.stem.lower()
        suffix_lower = img.suffix.lower()
        
        if name_lower == 'target' or suffix_lower in {'.jpg', '.jpeg'}:
            # Final image -> target.png
            target_path = target_scene_dir / "target.png"
            shutil.copy2(img, target_path)
        elif 'ev' in name_lower:
            # Ambient image - copy to ambient/
            shutil.copy2(img, ambient_dir / img.name)
        elif 'flash' in name_lower:
            # Flash image - copy to flash/
            shutil.copy2(img, flash_dir / img.name)
        else:
            # Unlabeled - try to infer from position or skip
            print(f"Warning: Unlabeled image {img.name} in {source_listing_dir}, skipping")


def transform_to_structured(
    preprocessed_dir: Path,
    output_dir: Path,
    val_split: float = 0.1,
    seed: int = 42,
) -> None:
    """
    Transform preprocessed data to structured training format.
    
    Args:
        preprocessed_dir: Root directory with preprocessed images
        output_dir: Output directory for structured data (structured-data/)
        val_split: Fraction for validation set
        seed: Random seed for train/val split
    """
    # Find all listings
    listings = find_all_listings(preprocessed_dir)
    
    if not listings:
        print(f"No listing directories found in {preprocessed_dir}")
        return
    
    print(f"Found {len(listings)} listings")
    
    # Split into train/val
    random.seed(seed)
    random.shuffle(listings)
    
    n_val = int(len(listings) * val_split)
    val_listings = listings[:n_val]
    train_listings = listings[n_val:]
    
    print(f"Train: {len(train_listings)}, Val: {len(val_listings)}")
    
    # Create output structure
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Process train listings
    print("\nOrganizing training data...")
    scene_counter = 1
    for collection_name, listing_dir in train_listings:
        scene_name = f"scene_{scene_counter:03d}"
        scene_dir = train_dir / scene_name
        organize_listing_to_scene(listing_dir, scene_dir)
        scene_counter += 1
        if scene_counter % 10 == 0:
            print(f"  Processed {scene_counter - 1} training scenes...")
    
    # Process val listings
    print("\nOrganizing validation data...")
    scene_counter = 1
    for collection_name, listing_dir in val_listings:
        scene_name = f"scene_{scene_counter:03d}"
        scene_dir = val_dir / scene_name
        organize_listing_to_scene(listing_dir, scene_dir)
        scene_counter += 1
        if scene_counter % 10 == 0:
            print(f"  Processed {scene_counter - 1} validation scenes...")
    
    print(f"\n✅ Structured data created in: {output_dir}")
    print(f"   Train: {len(train_listings)} scenes")
    print(f"   Val: {len(val_listings)} scenes")
    print(f"\nNext steps:")
    print(f"1. Update train/config.yaml with data paths:")
    print(f"   data:")
    print(f"     train_root: \"{output_dir}/train\"")
    print(f"     val_root: \"{output_dir}/val\"")


def main():
    parser = argparse.ArgumentParser(
        description="Transform preprocessed data to structured training format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script transforms preprocessed data into the structured format required for training:

Input structure:
  preprocessed-data/
    collection/
      listing/
        ev-6.png, ev-3.png, ev+0.png, ev+3.png, ev+6.png
        flash_01.png, flash_02.png, ...
        target.png

Output structure:
  structured-data/
    train/
      scene_001/
        ambient/
          ev-6.png, ev-3.png, ev+0.png, ev+3.png, ev+6.png
        flash/
          flash_01.png, flash_02.png, ...
        target.png
    val/
      scene_101/
        ...

Examples:
  # Default: 10% validation split
  python structure_training_data.py preprocessed-data/ structured-data/
  
  # Custom validation split
  python structure_training_data.py preprocessed-data/ structured-data/ --val-split 0.15
  
  # Custom random seed
  python structure_training_data.py preprocessed-data/ structured-data/ --seed 123
        """
    )
    parser.add_argument(
        "preprocessed_dir",
        type=Path,
        help="Directory with preprocessed images"
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Output directory for structured data (will create train/ and val/ subdirs)"
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Validation split fraction (default: 0.1)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/val split (default: 42)"
    )
    
    args = parser.parse_args()
    
    if not args.preprocessed_dir.exists():
        print(f"Error: Preprocessed directory does not exist: {args.preprocessed_dir}")
        return 1
    
    transform_to_structured(
        preprocessed_dir=args.preprocessed_dir,
        output_dir=args.output_dir,
        val_split=args.val_split,
        seed=args.seed,
    )
    
    return 0


if __name__ == "__main__":
    exit(main())

