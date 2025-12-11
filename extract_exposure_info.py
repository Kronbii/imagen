#!/usr/bin/env python3
"""
Extract Exposure Information from RAW Files

Extracts EV (exposure value) and related exposure metadata from RAW files
to help label ambient images according to their exposure settings.
"""

import argparse
import rawpy
from pathlib import Path
import json
from typing import Dict, Optional, Tuple


def calculate_ev_from_exposure(
    iso: float,
    aperture: float,
    shutter_speed: float,
) -> float:
    """
    Calculate EV (Exposure Value) from camera settings.
    
    EV = log2((aperture^2) / shutter_speed) - log2(ISO/100)
    
    Args:
        iso: ISO sensitivity
        aperture: Aperture (f-stop, e.g., 2.8)
        shutter_speed: Shutter speed in seconds (e.g., 1/60 = 0.0167)
        
    Returns:
        EV value
    """
    import math
    
    if aperture <= 0 or shutter_speed <= 0 or iso <= 0:
        return 0.0
    
    # EV calculation: log2(aperture^2 / shutter_speed) - log2(ISO/100)
    ev = math.log2((aperture ** 2) / shutter_speed) - math.log2(iso / 100.0)
    
    return ev


def extract_exposure_info(raw_path: str) -> Dict:
    """
    Extract exposure information from RAW file.
    
    Args:
        raw_path: Path to RAW file
        
    Returns:
        Dictionary with exposure information:
        - ev: Exposure value (relative to base exposure)
        - iso: ISO sensitivity
        - aperture: Aperture (f-stop)
        - shutter_speed: Shutter speed in seconds
        - exposure_bias: Exposure compensation/bias in EV
        - base_ev: Calculated base EV from settings
    """
    with rawpy.imread(raw_path) as raw:
        # Get camera white balance (for reference)
        wb = raw.camera_whitebalance
        
        # Extract EXIF-like metadata
        # Note: rawpy provides limited metadata, may need exifread or PIL for full EXIF
        
        # Try to get exposure settings from raw object
        # These may not all be available depending on camera/RAW format
        exposure_info = {
            'iso': getattr(raw, 'iso', None),
            'aperture': None,  # Usually not in rawpy
            'shutter_speed': None,  # Usually not in rawpy
            'exposure_bias': None,
            'base_ev': None,
            'ev': None,
        }
        
        # Try alternative method: use exifread or PIL for full EXIF
        try:
            import exifread
            with open(raw_path, 'rb') as f:
                tags = exifread.process_file(f, details=False)
                
                # Extract ISO
                if 'EXIF ISOSpeedRatings' in tags:
                    exposure_info['iso'] = float(tags['EXIF ISOSpeedRatings'].values[0])
                
                # Extract Aperture (FNumber)
                if 'EXIF FNumber' in tags:
                    exposure_info['aperture'] = float(tags['EXIF FNumber'].values[0])
                elif 'EXIF ApertureValue' in tags:
                    # Convert ApertureValue to f-stop
                    av = float(tags['EXIF ApertureValue'].values[0])
                    exposure_info['aperture'] = 2.0 ** (av / 2.0)
                
                # Extract Shutter Speed
                if 'EXIF ExposureTime' in tags:
                    exposure_info['shutter_speed'] = float(tags['EXIF ExposureTime'].values[0])
                elif 'EXIF ShutterSpeedValue' in tags:
                    # Convert ShutterSpeedValue to seconds
                    sv = float(tags['EXIF ShutterSpeedValue'].values[0])
                    exposure_info['shutter_speed'] = 1.0 / (2.0 ** sv)
                
                # Extract Exposure Bias/Compensation
                if 'EXIF ExposureBiasValue' in tags:
                    exposure_info['exposure_bias'] = float(tags['EXIF ExposureBiasValue'].values[0])
                
        except ImportError:
            # Fallback: try PIL/Pillow
            try:
                from PIL import Image
                from PIL.ExifTags import TAGS
                
                # Note: PIL may not read RAW files directly
                # This is a fallback for processed images
                pass
            except ImportError:
                pass
        
        # Calculate EV if we have the necessary info
        if (exposure_info['iso'] and 
            exposure_info['aperture'] and 
            exposure_info['shutter_speed']):
            
            base_ev = calculate_ev_from_exposure(
                exposure_info['iso'],
                exposure_info['aperture'],
                exposure_info['shutter_speed'],
            )
            exposure_info['base_ev'] = base_ev
            
            # EV relative to base (including exposure bias)
            if exposure_info['exposure_bias'] is not None:
                exposure_info['ev'] = exposure_info['exposure_bias']
            else:
                exposure_info['ev'] = 0.0  # Assume base exposure
        
        return exposure_info


def extract_relative_ev(raw_files: list) -> Dict[str, float]:
    """
    Extract relative EV values from a set of RAW files.
    
    This assumes the files are from an exposure bracket sequence.
    The base exposure (usually 0 EV) is determined, and others
    are calculated relative to it.
    
    Args:
        raw_files: List of RAW file paths
        
    Returns:
        Dictionary mapping file paths to relative EV values
    """
    exposure_data = {}
    
    # Extract all exposure info
    for raw_path in raw_files:
        info = extract_exposure_info(str(raw_path))
        exposure_data[raw_path] = info
    
    # Find base exposure (usually the one with EV closest to 0, or middle exposure)
    # For bracketing, we can use exposure_bias or calculate from settings
    
    # Method 1: Use exposure_bias if available
    ev_values = {}
    for path, info in exposure_data.items():
        if info['ev'] is not None:
            ev_values[path] = info['ev']
        elif info['base_ev'] is not None:
            # Use base_ev as fallback
            ev_values[path] = info['base_ev']
    
    # If we have exposure_bias, use that directly
    if any(info.get('exposure_bias') is not None for info in exposure_data.values()):
        return {str(path): info.get('exposure_bias', 0.0) 
                for path, info in exposure_data.items()}
    
    # Method 2: Calculate relative EV from shutter speeds
    # (assuming same ISO and aperture for bracketing)
    shutter_speeds = {}
    for path, info in exposure_data.items():
        if info['shutter_speed']:
            shutter_speeds[path] = info['shutter_speed']
    
    if len(shutter_speeds) > 1:
        # Find reference (usually middle or longest)
        sorted_speeds = sorted(shutter_speeds.items(), key=lambda x: x[1])
        ref_speed = sorted_speeds[len(sorted_speeds) // 2][1]  # Middle exposure
        
        # Calculate relative EV
        import math
        relative_ev = {}
        for path, speed in shutter_speeds.items():
            if speed > 0 and ref_speed > 0:
                ev_diff = math.log2(ref_speed / speed)
                relative_ev[str(path)] = ev_diff
            else:
                relative_ev[str(path)] = 0.0
        
        return relative_ev
    
    # Fallback: return zeros
    return {str(path): 0.0 for path in raw_files}


def rename_files_with_ev(
    raw_files: list,
    output_dir: Optional[Path] = None,
    dry_run: bool = True,
) -> None:
    """
    Rename or copy RAW files with EV labels in filename.
    
    Args:
        raw_files: List of RAW file paths
        output_dir: Output directory (if None, renames in place)
        dry_run: If True, only print what would be done
    """
    ev_map = extract_relative_ev(raw_files)
    
    for raw_path in raw_files:
        raw_path = Path(raw_path)
        ev = ev_map.get(str(raw_path), 0.0)
        
        # Format EV as ev+6 or ev-6 (no decimal for whole numbers)
        if ev == int(ev):
            if ev >= 0:
                ev_str = f"ev+{int(ev)}"
            else:
                ev_str = f"ev{int(ev)}"  # Negative sign included
        else:
            if ev >= 0:
                ev_str = f"ev+{ev:.1f}"
            else:
                ev_str = f"ev{ev:.1f}"  # Negative sign included
        
        # Create new filename
        new_name = f"{raw_path.stem}_{ev_str}{raw_path.suffix}"
        
        if output_dir:
            new_path = output_dir / new_name
            action = "Copy"
        else:
            new_path = raw_path.parent / new_name
            action = "Rename"
        
        if dry_run:
            print(f"[DRY RUN] {action}: {raw_path.name} -> {new_name} (EV: {ev:+.2f})")
        else:
            if output_dir:
                import shutil
                shutil.copy2(raw_path, new_path)
                print(f"Copied: {raw_path.name} -> {new_path.name} (EV: {ev:+.2f})")
            else:
                raw_path.rename(new_path)
                print(f"Renamed: {raw_path.name} -> {new_name} (EV: {ev:+.2f})")


def main():
    parser = argparse.ArgumentParser(
        description="Extract exposure information from RAW files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract exposure info from a single file
  python extract_exposure_info.py image.ARW
  
  # Extract from all RAW files in a directory
  python extract_exposure_info.py --dir data/Columbus/02488/
  
  # Rename files with EV labels (dry run)
  python extract_exposure_info.py --dir data/Columbus/02488/ --rename --dry-run
  
  # Rename files with EV labels (actually rename)
  python extract_exposure_info.py --dir data/Columbus/02488/ --rename
  
  # Save exposure info to JSON
  python extract_exposure_info.py --dir data/Columbus/02488/ --output exposure_info.json
        """
    )
    parser.add_argument(
        "input",
        nargs="*",
        help="Input RAW file(s) or directory"
    )
    parser.add_argument(
        "--dir", "-d",
        type=str,
        help="Directory containing RAW files"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output JSON file for exposure info"
    )
    parser.add_argument(
        "--rename", "-r",
        action="store_true",
        help="Rename files with EV labels"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Dry run (don't actually rename)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Output directory for renamed files (copies instead of renaming)"
    )
    
    args = parser.parse_args()
    
    # Collect RAW files
    raw_files = []
    
    if args.dir:
        raw_dir = Path(args.dir)
        raw_extensions = {'.arw', '.ARW', '.dng', '.DNG', '.cr2', '.CR2', '.nef', '.NEF'}
        raw_files.extend([f for f in raw_dir.iterdir() 
                         if f.is_file() and f.suffix in raw_extensions])
    
    if args.input:
        for inp in args.input:
            inp_path = Path(inp)
            if inp_path.is_file():
                raw_files.append(inp_path)
            elif inp_path.is_dir():
                raw_extensions = {'.arw', '.ARW', '.dng', '.DNG', '.cr2', '.CR2', '.nef', '.NEF'}
                raw_files.extend([f for f in inp_path.iterdir() 
                                 if f.is_file() and f.suffix in raw_extensions])
    
    if not raw_files:
        print("No RAW files found!")
        return
    
    print(f"Found {len(raw_files)} RAW file(s)")
    
    # Extract exposure info
    if args.rename:
        output_dir = Path(args.output_dir) if args.output_dir else None
        rename_files_with_ev(raw_files, output_dir, dry_run=args.dry_run)
    else:
        # Extract and display/save info
        all_info = {}
        for raw_path in raw_files:
            print(f"\nProcessing: {raw_path.name}")
            info = extract_exposure_info(str(raw_path))
            all_info[str(raw_path)] = info
            
            print(f"  ISO: {info.get('iso', 'N/A')}")
            print(f"  Aperture: {info.get('aperture', 'N/A')}")
            print(f"  Shutter Speed: {info.get('shutter_speed', 'N/A')}s")
            print(f"  Exposure Bias: {info.get('exposure_bias', 'N/A')} EV")
            print(f"  Base EV: {info.get('base_ev', 'N/A')}")
            print(f"  EV: {info.get('ev', 'N/A')}")
        
        # Save to JSON if requested
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(all_info, f, indent=2)
            print(f"\nSaved exposure info to: {args.output}")


if __name__ == "__main__":
    main()

