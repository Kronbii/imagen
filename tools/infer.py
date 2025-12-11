#!/usr/bin/env python3
"""
Command-line tool for running inference on a single folder.

Usage:
    python tools/infer.py \
      --checkpoint path/to/model_epoch_150.pt \
      --input-dir /path/to/listing/room_01 \
      --output-dir /path/to/output/room_01
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.api import run_inference


def main():
    parser = argparse.ArgumentParser(
        description='Run Flambient Fusion Model inference on a folder'
    )
    parser.add_argument(
        '--checkpoint', type=str, required=True,
        help='Path to model checkpoint (.pt file)'
    )
    parser.add_argument(
        '--input-dir', type=str, required=True,
        help='Input directory containing exposure stacks'
    )
    parser.add_argument(
        '--output-dir', type=str, required=True,
        help='Output directory for results'
    )
    parser.add_argument(
        '--config', type=str, default=None,
        help='Optional path to config.yaml (for model parameters)'
    )
    parser.add_argument(
        '--device', type=str, default=None,
        help='Device override (cuda, cpu, cuda:0, etc.)'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    
    input_path = Path(args.input_dir)
    if not input_path.exists():
        print(f"Error: Input directory not found: {args.input_dir}")
        sys.exit(1)
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading checkpoint: {args.checkpoint}")
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    if args.config:
        print(f"Config file: {args.config}")
    print()
    
    # Run inference
    try:
        result = run_inference(
            model_checkpoint=str(checkpoint_path),
            input_dir=str(input_path),
            output_dir=str(output_path),
            config_path=args.config,
            device=args.device,
        )
        
        # Print results
        print("Inference completed successfully!")
        print(f"  Found {result['n_ambient_loaded']} ambient exposures")
        print(f"  Found {result['n_flash_loaded']} flash exposures")
        print(f"  Flash available: {result['flash_available']}")
        print(f"  Image size: {result['image_size']}")
        print(f"  Output saved to: {result['output_dir']}")
        print()
        print("Output files:")
        output_path = Path(result['output_dir'])
        for file in sorted(output_path.glob('*')):
            if file.is_file():
                print(f"  - {file.name}")
        
    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

