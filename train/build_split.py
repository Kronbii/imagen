#!/usr/bin/env python3
"""
Build train/val split index for Flambient dataset.
Scans dataset directories and generates JSON index files.
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any
import random


def discover_scenes(data_root: Path) -> List[Dict[str, Any]]:
    """
    Discover all scenes in dataset directory.
    
    Returns:
        List of scene dictionaries with file paths
    """
    scenes = []
    
    if not data_root.exists():
        print(f"Warning: Data root {data_root} does not exist")
        return scenes
    
    # Iterate through scene directories
    for scene_dir in sorted(data_root.iterdir()):
        if not scene_dir.is_dir():
            continue
        
        scene_info = {
            'name': scene_dir.name,
            'path': str(scene_dir),
            'ambient': [],
            'flash': [],
            'target': None,
            'metadata': {},
        }
        
        # Try structured format (ambient/, flash/ subdirs)
        ambient_dir = scene_dir / 'ambient'
        flash_dir = scene_dir / 'flash'
        
        if ambient_dir.exists():
            # Structured format
            ambient_files = sorted(ambient_dir.glob('*.png'))
            scene_info['ambient'] = [str(f) for f in ambient_files]
            
            if flash_dir.exists():
                flash_files = sorted(flash_dir.glob('*.png'))
                scene_info['flash'] = [str(f) for f in flash_files]
            
            # Find target
            target_candidates = ['target.png', 'final.png', 'edited.png']
            for tc in target_candidates:
                target_path = scene_dir / tc
                if target_path.exists():
                    scene_info['target'] = str(target_path)
                    break
        else:
            # Flat format - look for naming patterns
            all_pngs = list(scene_dir.glob('*.png'))
            
            for png_file in all_pngs:
                name = png_file.stem.lower()
                
                # Ambient detection
                if 'ev' in name or 'ambient' in name or 'bracket' in name:
                    scene_info['ambient'].append(str(png_file))
                # Flash detection
                elif 'flash' in name:
                    scene_info['flash'].append(str(png_file))
                # Target detection
                elif name in ['target', 'final', 'edited', 'output']:
                    scene_info['target'] = str(png_file)
            
            scene_info['ambient'] = sorted(scene_info['ambient'])
            scene_info['flash'] = sorted(scene_info['flash'])
        
        # Load metadata if available
        metadata_path = scene_dir / 'metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                scene_info['metadata'] = json.load(f)
        
        # Validate scene
        if len(scene_info['ambient']) == 0:
            print(f"Warning: Scene {scene_dir.name} has no ambient images, skipping")
            continue
        if scene_info['target'] is None:
            print(f"Warning: Scene {scene_dir.name} has no target image, skipping")
            continue
        
        scenes.append(scene_info)
    
    return scenes


def create_split(
    scenes: List[Dict[str, Any]],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple:
    """
    Split scenes into train and validation sets.
    
    Args:
        scenes: List of scene dictionaries
        val_ratio: Fraction for validation
        seed: Random seed
        
    Returns:
        (train_scenes, val_scenes)
    """
    random.seed(seed)
    random.shuffle(scenes)
    
    n_val = int(len(scenes) * val_ratio)
    n_train = len(scenes) - n_val
    
    train_scenes = scenes[:n_train]
    val_scenes = scenes[n_train:]
    
    return train_scenes, val_scenes


def main():
    parser = argparse.ArgumentParser(
        description='Build train/val split index for Flambient dataset'
    )
    parser.add_argument(
        '--data_root', type=str, required=True,
        help='Root directory containing scene folders'
    )
    parser.add_argument(
        '--output_dir', type=str, default='./data',
        help='Output directory for index files'
    )
    parser.add_argument(
        '--val_ratio', type=float, default=0.1,
        help='Validation split ratio'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for reproducible split'
    )
    
    args = parser.parse_args()
    
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Scanning dataset: {data_root}")
    scenes = discover_scenes(data_root)
    print(f"Found {len(scenes)} scenes")
    
    if len(scenes) == 0:
        print("Error: No valid scenes found!")
        return
    
    # Create split
    train_scenes, val_scenes = create_split(
        scenes, val_ratio=args.val_ratio, seed=args.seed
    )
    
    print(f"Train scenes: {len(train_scenes)}")
    print(f"Val scenes: {len(val_scenes)}")
    
    # Save index files
    train_index_path = output_dir / 'train_index.json'
    val_index_path = output_dir / 'val_index.json'
    
    with open(train_index_path, 'w') as f:
        json.dump(train_scenes, f, indent=2)
    print(f"Saved train index: {train_index_path}")
    
    with open(val_index_path, 'w') as f:
        json.dump(val_scenes, f, indent=2)
    print(f"Saved val index: {val_index_path}")
    
    # Save summary
    summary = {
        'total_scenes': len(scenes),
        'train_scenes': len(train_scenes),
        'val_scenes': len(val_scenes),
        'val_ratio': args.val_ratio,
        'seed': args.seed,
    }
    
    summary_path = output_dir / 'split_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {summary_path}")


if __name__ == '__main__':
    main()

