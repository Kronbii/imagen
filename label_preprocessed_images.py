#!/usr/bin/env python3
"""
Label Preprocessed Images According to Training Pipeline Requirements

Labels images in each listing directory:
- Ambient images: ev-6, ev-3, ev+0, ev+3, ev+6 (sorted by filename number)
- Flash images: flash_01, flash_02, flash_03, ... (starting after ambient images)
- Final JPG: target.png (or kept as is)

Rules:
- Ambient: 5 images, lowest number = ev-6, next = ev-3, etc.
- Flash: All remaining images after ambient, starting from n+1 where n is ev+6
- JPG: Renamed to target.png (or final.png)
"""

import argparse
import re
from pathlib import Path
from typing import List, Tuple, Optional
import shutil


def extract_number_from_filename(filename: str) -> Optional[int]:
    """
    Extract numeric sequence from filename.
    
    Examples:
        DSC05497.png -> 5497
        IMG_1234.ARW -> 1234
        image_005.png -> 5
        DSC02477_ev-6.png -> 2477 (prioritize original number, not EV)
        
    Args:
        filename: Filename (with or without extension)
        
    Returns:
        Extracted number or None if not found
    """
    # Remove extension
    stem = Path(filename).stem
    
    # If already labeled (contains ev or flash), extract number before the label
    # e.g., DSC02477_ev-6 -> extract from DSC02477 part
    if '_ev' in stem or '_flash' in stem or 'ev-' in stem or 'ev+' in stem:
        # Split on underscore and take the first part
        parts = stem.split('_')
        if parts:
            stem = parts[0]
    
    # Find all sequences of digits
    numbers = re.findall(r'\d+', stem)
    
    if not numbers:
        return None
    
    # Use the longest number sequence (most likely the image number)
    longest = max(numbers, key=len)
    return int(longest)


def is_already_labeled(filename: str) -> bool:
    """
    Check if a file is already correctly labeled.
    
    Args:
        filename: Filename to check
        
    Returns:
        True if already labeled with ev or flash pattern
    """
    name_lower = filename.lower()
    # Check for ev pattern: ev-6, ev+3, ev+0, etc.
    if re.match(r'^ev[+-]?\d+\.(png|jpg|jpeg)$', name_lower):
        return True
    # Check for flash pattern: flash_01, flash_02, etc.
    if re.match(r'^flash_\d+\.(png|jpg|jpeg)$', name_lower):
        return True
    # Check for target pattern
    if name_lower.startswith('target.'):
        return True
    return False


def classify_images(image_files: List[Path]) -> Tuple[List[Path], List[Path], List[Path]]:
    """
    Classify images into ambient, flash, and final (JPG) categories.
    
    Args:
        image_files: List of image file paths
        
    Returns:
        (ambient_files, flash_files, final_files)
    """
    ambient = []
    flash = []
    final = []
    
    # First, check if files are already labeled
    already_labeled_ambient = []
    already_labeled_flash = []
    unlabeled_png = []
    unlabeled_jpg = []
    
    for img_path in image_files:
        if is_already_labeled(img_path.name):
            name_lower = img_path.name.lower()
            if name_lower.startswith('ev'):
                already_labeled_ambient.append(img_path)
            elif name_lower.startswith('flash'):
                already_labeled_flash.append(img_path)
            elif name_lower.startswith('target'):
                final.append(img_path)
        else:
            suffix_lower = img_path.suffix.lower()
            if suffix_lower in {'.jpg', '.jpeg'}:
                unlabeled_jpg.append(img_path)
            elif suffix_lower == '.png':
                unlabeled_png.append(img_path)
    
    # If we have already-labeled files, use them
    if already_labeled_ambient or already_labeled_flash:
        # Sort already-labeled ambient by EV value
        def get_ev_value(path: Path) -> int:
            match = re.search(r'ev([+-]?\d+)', path.name.lower())
            if match:
                return int(match.group(1))
            return 0
        
        already_labeled_ambient.sort(key=get_ev_value)
        ambient.extend(already_labeled_ambient)
        
        # Sort already-labeled flash by number
        def get_flash_number(path: Path) -> int:
            match = re.search(r'flash_(\d+)', path.name.lower())
            if match:
                return int(match.group(1))
            return 0
        
        already_labeled_flash.sort(key=get_flash_number)
        flash.extend(already_labeled_flash)
    
    # Process unlabeled files (for backward compatibility)
    # Separate JPG files (final images) from PNG files (exposure stacks)
    jpg_numbers = set()  # Track JPG numbers to handle duplicate PNGs
    
    for img_path in unlabeled_jpg:
        final.append(img_path)
        # Track the number of this JPG
        num = extract_number_from_filename(img_path.name)
        if num is not None:
            jpg_numbers.add(num)
    
    # Sort PNG files by number
    png_with_numbers = []
    for img in unlabeled_png:
        num = extract_number_from_filename(img.name)
        if num is not None:
            png_with_numbers.append((num, img))
    
    png_with_numbers.sort(key=lambda x: x[0])
    
    # First 5 unlabeled PNGs are ambient, rest are flash
    for i, (num, img) in enumerate(png_with_numbers):
        if i < 5:
            ambient.append(img)
        else:
            flash.append(img)
    
    return ambient, flash, final


def label_listing_directory(
    listing_dir: Path,
    dry_run: bool = True,
    target_name: str = 'target.png',
    keep_jpg: bool = False,
) -> None:
    """
    Label all images in a listing directory.
    
    Args:
        listing_dir: Directory containing images for one listing
        dry_run: If True, only print what would be done
        target_name: Name for final JPG file (target.png or final.png)
        keep_jpg: If True, keep JPG with original name instead of renaming
    """
    if not listing_dir.exists() or not listing_dir.is_dir():
        print(f"Skipping {listing_dir}: not a directory")
        return
    
    # Find all image files
    image_extensions = {'.png', '.PNG', '.jpg', '.JPG', '.jpeg', '.JPEG'}
    all_images = [f for f in listing_dir.iterdir() 
                  if f.is_file() and f.suffix in image_extensions]
    
    if not all_images:
        print(f"No images found in {listing_dir}")
        return
    
    # Classify images
    ambient_files, flash_files, final_files = classify_images(all_images)
    
    # Sort ambient files
    # If already labeled, sort by EV value; otherwise sort by number
    ambient_with_sort_key = []
    for img in ambient_files:
        if is_already_labeled(img.name):
            # Extract EV value from filename
            match = re.search(r'ev([+-]?\d+)', img.name.lower())
            if match:
                ev_value = int(match.group(1))
                ambient_with_sort_key.append((ev_value, img))
            else:
                print(f"Warning: Could not extract EV from {img.name}, skipping")
        else:
            # Extract number from filename
            num = extract_number_from_filename(img.name)
            if num is not None:
                ambient_with_sort_key.append((num, img))
            else:
                print(f"Warning: Could not extract number from {img.name}, skipping")
    
    ambient_with_sort_key.sort(key=lambda x: x[0])
    
    # Check we have exactly 5 ambient images
    if len(ambient_with_sort_key) != 5:
        print(f"Warning: Expected 5 ambient images, found {len(ambient_with_sort_key)} in {listing_dir}")
        print(f"  Files: {[img.name for _, img in ambient_with_sort_key]}")
    
    # EV values for 5-shot bracket
    ev_values = [-6, -3, 0, 3, 6]
    
    # Label ambient images (just EV, no original filename)
    ambient_renames = []
    
    # Check if all ambient files are already correctly labeled
    ambient_already_correct = True
    for i, (sort_key, img) in enumerate(ambient_with_sort_key):
        if i < len(ev_values):
            ev = ev_values[i]
            if ev >= 0:
                expected_name = f"ev+{ev}{img.suffix}"
            else:
                expected_name = f"ev{ev}{img.suffix}"
            
            if img.name != expected_name:
                ambient_already_correct = False
                break
    
    if not ambient_already_correct:
        for i, (sort_key, img) in enumerate(ambient_with_sort_key):
            if i < len(ev_values):
                ev = ev_values[i]
                if ev >= 0:
                    new_name = f"ev+{ev}{img.suffix}"
                else:
                    new_name = f"ev{ev}{img.suffix}"
                
                new_path = listing_dir / new_name
                
                # Skip if already correctly labeled
                if img.name == new_name:
                    continue
                
                ambient_renames.append((img, new_path, f"EV {ev:+.1f}"))
    
    # Find highest ambient number to determine flash starting point (for unlabeled files)
    # This is only used for logging, not for flash classification
    if ambient_with_sort_key and not is_already_labeled(ambient_with_sort_key[-1][1].name):
        highest_ambient_num = ambient_with_sort_key[-1][0]
    else:
        highest_ambient_num = 0
    
    # Flash files are already sorted by number from classify_images
    # Label flash images (just flash_XX, no original filename)
    flash_renames = []
    
    # Check if flash files are already correctly labeled
    flash_already_correct = True
    if flash_files:
        for i, img in enumerate(flash_files, start=1):
            expected_name = f"flash_{i:02d}{img.suffix}"
            if img.name != expected_name:
                flash_already_correct = False
                break
    
    if not flash_already_correct:
        for i, img in enumerate(flash_files, start=1):
            new_name = f"flash_{i:02d}{img.suffix}"
            new_path = listing_dir / new_name
            
            # Skip if already correctly labeled
            if img.name == new_name:
                continue
            
            flash_renames.append((img, new_path, f"Flash {i}"))
    
    # Handle final JPG
    final_renames = []
    for img in final_files:
        if keep_jpg:
            # Keep original name
            final_renames.append((img, img, "Final (keep original)"))
        else:
            # Rename to target.png
            new_path = listing_dir / target_name
            final_renames.append((img, new_path, f"Final -> {target_name}"))
    
    # Print or execute renames
    print(f"\n{listing_dir.name}:")
    print(f"  Ambient images: {len(ambient_renames)}")
    print(f"  Flash images: {len(flash_renames)}")
    print(f"  Final images: {len(final_renames)}")
    
    if dry_run:
        print("  [DRY RUN] Would rename:")
        for old_path, new_path, label in ambient_renames + flash_renames + final_renames:
            if old_path != new_path:
                print(f"    {old_path.name:40s} -> {new_path.name:40s} ({label})")
    else:
        # Actually rename files
        renamed_count = 0
        for old_path, new_path, label in ambient_renames + flash_renames + final_renames:
            if old_path != new_path:
                if new_path.exists() and new_path != old_path:
                    print(f"  Warning: {new_path.name} already exists, skipping {old_path.name}")
                else:
                    old_path.rename(new_path)
                    renamed_count += 1
        print(f"  Renamed {renamed_count} files")


def process_preprocessed_directory(
    preprocessed_dir: Path,
    dry_run: bool = True,
    target_name: str = 'target.png',
    keep_jpg: bool = False,
    listing_pattern: Optional[str] = None,
    collection_pattern: Optional[str] = None,
) -> None:
    """
    Process all listing directories in preprocessed data directory.
    
    Structure: preprocessed_dir/collection/listing/images
    Example: preprocessed-data/Columbus/02488/*.png
    
    Can handle:
    - Root directory: preprocessed-data/ (processes all collections/listings)
    - Collection directory: preprocessed-data/Columbus/ (processes all listings in collection)
    - Listing directory: preprocessed-data/Columbus/02488/ (processes single listing)
    
    Args:
        preprocessed_dir: Root, collection, or listing directory
        dry_run: If True, only print what would be done
        target_name: Name for final JPG file
        keep_jpg: If True, keep JPG with original name
        listing_pattern: Optional pattern to match listing directories (e.g., "02488")
        collection_pattern: Optional pattern to match collection directories (e.g., "Columbus")
    """
    if not preprocessed_dir.exists():
        print(f"Error: Directory does not exist: {preprocessed_dir}")
        return
    
    # Check if this is a listing directory (has image files directly)
    image_extensions = {'.png', '.PNG', '.jpg', '.JPG', '.jpeg', '.JPEG'}
    has_images = any(f.is_file() and f.suffix.lower() in {ext.lower() for ext in image_extensions} 
                     for f in preprocessed_dir.iterdir())
    
    if has_images:
        # This is a listing directory - process it directly
        print(f"Processing listing directory: {preprocessed_dir.name}")
        print("=" * 60)
        label_listing_directory(
            preprocessed_dir,
            dry_run=dry_run,
            target_name=target_name,
            keep_jpg=keep_jpg,
        )
        print("\n" + "=" * 60)
        if dry_run:
            print("DRY RUN complete. Use --no-dry-run to actually rename files.")
        else:
            print("Labeling complete!")
        return
    
    # Check if this is a collection directory (has listing subdirectories)
    listing_dirs = []
    for item in preprocessed_dir.iterdir():
        if item.is_dir():
            # Check if subdirectory has images (it's a listing)
            sub_has_images = any(f.is_file() and f.suffix.lower() in {ext.lower() for ext in image_extensions}
                                for f in item.iterdir())
            if sub_has_images:
                if listing_pattern is None or listing_pattern in item.name:
                    listing_dirs.append(item)
    
    if listing_dirs:
        # This is a collection directory - process all listings
        print(f"Found {len(listing_dirs)} listing(s) in {preprocessed_dir.name}")
        print("=" * 60)
        for listing_dir in sorted(listing_dirs):
            label_listing_directory(
                listing_dir,
                dry_run=dry_run,
                target_name=target_name,
                keep_jpg=keep_jpg,
            )
        print("\n" + "=" * 60)
        if dry_run:
            print("DRY RUN complete. Use --no-dry-run to actually rename files.")
        else:
            print("Labeling complete!")
        return
    
    # This is the root directory - find collections
    collection_dirs = []
    for item in preprocessed_dir.iterdir():
        if item.is_dir():
            if collection_pattern is None or collection_pattern in item.name:
                collection_dirs.append(item)
    
    if not collection_dirs:
        print(f"No collection directories found in {preprocessed_dir}")
        return
    
    # Find all listing directories in all collections
    all_listing_dirs = []
    for collection_dir in collection_dirs:
        for item in collection_dir.iterdir():
            if item.is_dir():
                # Check if it's a listing (has images)
                sub_has_images = any(f.is_file() and f.suffix.lower() in {ext.lower() for ext in image_extensions}
                                    for f in item.iterdir())
                if sub_has_images:
                    if listing_pattern is None or listing_pattern in item.name:
                        all_listing_dirs.append(item)
    
    if not all_listing_dirs:
        print(f"No listing directories found in {preprocessed_dir}")
        return
    
    print(f"Found {len(collection_dirs)} collection(s) with {len(all_listing_dirs)} listing(s) total")
    print("=" * 60)
    
    for listing_dir in sorted(all_listing_dirs):
        label_listing_directory(
            listing_dir,
            dry_run=dry_run,
            target_name=target_name,
            keep_jpg=keep_jpg,
        )
    
    print("\n" + "=" * 60)
    if dry_run:
        print("DRY RUN complete. Use --no-dry-run to actually rename files.")
    else:
        print("Labeling complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Label preprocessed images for training pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Dry run (see what would happen)
  python label_preprocessed_images.py preprocessed_data/
  
  # Actually rename files
  python label_preprocessed_images.py preprocessed_data/ --no-dry-run
  
  # Process specific listing
  python label_preprocessed_images.py preprocessed_data/ --listing 02488
  
  # Keep JPG files with original names
  python label_preprocessed_images.py preprocessed_data/ --keep-jpg
  
  # Use 'final.png' instead of 'target.png'
  python label_preprocessed_images.py preprocessed_data/ --target final.png
        """
    )
    parser.add_argument(
        "preprocessed_dir",
        type=Path,
        help="Root directory containing preprocessed listing directories"
    )
    parser.add_argument(
        "--listing", "-l",
        type=str,
        help="Process only specific listing (e.g., '02488')"
    )
    parser.add_argument(
        "--collection", "-c",
        type=str,
        help="Process only specific collection (e.g., 'Columbus')"
    )
    parser.add_argument(
        "--no-dry-run",
        action="store_true",
        help="Actually rename files (default is dry run)"
    )
    parser.add_argument(
        "--target",
        type=str,
        default="target.png",
        help="Name for final JPG file (default: target.png)"
    )
    parser.add_argument(
        "--keep-jpg",
        action="store_true",
        help="Keep JPG files with original names instead of renaming to target.png"
    )
    
    args = parser.parse_args()
    
    process_preprocessed_directory(
        preprocessed_dir=args.preprocessed_dir,
        dry_run=not args.no_dry_run,
        target_name=args.target,
        keep_jpg=args.keep_jpg,
        listing_pattern=args.listing,
        collection_pattern=args.collection,
    )


if __name__ == "__main__":
    main()

