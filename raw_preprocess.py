#!/usr/bin/env python3
"""
RAW Image Preprocessing Prototype for V1 Model

This script performs minimal preprocessing of RAW files:
1. RAW Decode and Demosaic (linear sRGB, camera white balance)
2. Exposure Adjustment (EV-based)
3. Value Clipping and Normalization
4. Save as 16-bit Linear PNG
"""

import argparse
import numpy as np
import rawpy
from pathlib import Path


def decode_raw(raw_path: str) -> np.ndarray:
    """
    Decode RAW file and demosaic to linear RGB.
    
    Uses camera white balance multipliers, disables auto-brightening,
    keeps data linear (no gamma), and outputs in linear sRGB color space.
    
    Args:
        raw_path: Path to the RAW file
        
    Returns:
        Linear RGB image as float32 array normalized to [0, 1]
    """
    with rawpy.imread(raw_path) as raw:
        # Process with specific settings for linear output
        rgb = raw.postprocess(
            # Use camera white balance
            use_camera_wb=True,
            # Disable auto-brightening
            no_auto_bright=True,
            # Output in 16-bit for maximum precision
            output_bps=16,
            # Linear gamma (no gamma curve applied)
            gamma=(1, 1),
            # Output in sRGB color space
            output_color=rawpy.ColorSpace.sRGB,
            # High-quality demosaicing (AHD algorithm)
            demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
        )
    
    # Convert to float32 and normalize to [0, 1]
    rgb_float = rgb.astype(np.float32) / 65535.0
    
    return rgb_float


def adjust_exposure(image: np.ndarray, ev: float) -> np.ndarray:
    """
    Apply exposure adjustment in EV (exposure value).
    
    +1 EV doubles brightness, -1 EV halves it.
    
    Args:
        image: Linear RGB image as float32 array
        ev: Exposure adjustment in EV stops
        
    Returns:
        Exposure-adjusted image
    """
    multiplier = 2.0 ** ev
    return image * multiplier


def clip_and_normalize(image: np.ndarray) -> np.ndarray:
    """
    Clip values to valid [0, 1] range.
    
    Removes out-of-bounds values that may occur after exposure adjustments.
    
    Args:
        image: Linear RGB image as float32 array
        
    Returns:
        Clipped image with values in [0, 1]
    """
    return np.clip(image, 0.0, 1.0)


def save_linear_png(image: np.ndarray, output_path: str) -> None:
    """
    Save image as 16-bit linear PNG.
    
    No gamma, no tone curve, no contrast changes, no sharpening,
    no noise reduction. Pure linear data preservation.
    
    Args:
        image: Linear RGB image as float32 array in [0, 1] range
        output_path: Path for output PNG file
    """
    import cv2
    
    # Convert to 16-bit unsigned integer
    image_16bit = (image * 65535.0).astype(np.uint16)
    
    # OpenCV expects BGR order, so convert from RGB
    image_bgr = cv2.cvtColor(image_16bit, cv2.COLOR_RGB2BGR)
    
    # Save with maximum PNG compression (lossless)
    cv2.imwrite(output_path, image_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    
    print(f"Saved: {output_path}")


def process_raw(
    input_path: str,
    output_path: str | None = None,
    ev: float = 0.0,
    verbose: bool = True
) -> np.ndarray:
    """
    Complete RAW preprocessing pipeline.
    
    Args:
        input_path: Path to input RAW file
        output_path: Path for output PNG (auto-generated if None)
        ev: Exposure adjustment in EV stops (default: 0)
        verbose: Print progress information
        
    Returns:
        Processed linear RGB image as float32 array
    """
    input_path = Path(input_path)
    
    if output_path is None:
        output_path = input_path.with_stem(input_path.stem + "_linear").with_suffix(".png")
    else:
        output_path = Path(output_path)
    
    if verbose:
        print(f"Processing: {input_path}")
        print(f"  EV adjustment: {ev:+.2f}")
    
    # Step 1: RAW Decode and Demosaic
    if verbose:
        print("  Step 1: Decoding RAW and demosaicing...")
    image = decode_raw(str(input_path))
    if verbose:
        print(f"    Image shape: {image.shape}")
        print(f"    Value range: [{image.min():.4f}, {image.max():.4f}]")
    
    # Step 2: Exposure Adjustment
    if ev != 0.0:
        if verbose:
            print(f"  Step 2: Applying {ev:+.2f} EV exposure adjustment...")
        image = adjust_exposure(image, ev)
        if verbose:
            print(f"    Value range after: [{image.min():.4f}, {image.max():.4f}]")
    
    # Step 3: Clip and Normalize
    if verbose:
        print("  Step 3: Clipping to valid range...")
    clipped_count = np.sum(image > 1.0) + np.sum(image < 0.0)
    image = clip_and_normalize(image)
    if verbose and clipped_count > 0:
        total_pixels = image.size
        print(f"    Clipped {clipped_count} values ({100*clipped_count/total_pixels:.2f}%)")
    
    # Step 4: Save as 16-bit Linear PNG
    if verbose:
        print("  Step 4: Saving as 16-bit linear PNG...")
    save_linear_png(image, str(output_path))
    
    if verbose:
        print("Done!")
    
    return image


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess RAW images for V1 model training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python raw_preprocess.py image.ARW
  python raw_preprocess.py image.ARW -o output.png
  python raw_preprocess.py image.ARW --ev +1.5
  python raw_preprocess.py *.ARW --ev -0.5
        """
    )
    parser.add_argument(
        "input",
        nargs="+",
        help="Input RAW file(s) to process"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output PNG path (only valid with single input file)"
    )
    parser.add_argument(
        "--ev",
        type=float,
        default=0.0,
        help="Exposure adjustment in EV stops (default: 0)"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress progress output"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.output and len(args.input) > 1:
        parser.error("--output can only be used with a single input file")
    
    # Process each input file
    for input_path in args.input:
        output_path = args.output if len(args.input) == 1 else None
        process_raw(
            input_path=input_path,
            output_path=output_path,
            ev=args.ev,
            verbose=not args.quiet
        )


if __name__ == "__main__":
    main()

