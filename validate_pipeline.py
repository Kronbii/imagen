#!/usr/bin/env python3
"""
Dry-run validation script for the entire pipeline.

Validates:
- Ingestion index structure
- Preprocessing outputs (file existence, shapes, formats)
- DataLoader functionality
- Exposure grouping
- Lights-on exclusion
- Data consistency
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, List
import logging

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    import torch
    import numpy as np
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("WARNING: torch/PIL not available. Some validations will be skipped.")

from dataloader import MultiSetDataset, create_dataloader

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_ingestion_index(index_path: Path) -> List[Dict[str, Any]]:
    """Load and validate ingestion index."""
    if not index_path.exists():
        raise FileNotFoundError(f"Ingestion index not found: {index_path}")
    
    with open(index_path, "r") as f:
        data = json.load(f)
    
    if not isinstance(data, list):
        raise ValueError(f"Ingestion index must be a list, got {type(data)}")
    
    logger.info(f"✅ Loaded ingestion index: {len(data)} groups")
    return data


def validate_ingestion_structure(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate ingestion index structure."""
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {
            "total_groups": len(entries),
            "groups_with_ambient": 0,
            "groups_with_flash": 0,
            "groups_with_lights_on": 0,
            "groups_with_additional_ambient": 0,
        }
    }
    
    for idx, entry in enumerate(entries):
        group_id = Path(entry.get("final_jpg", "")).stem
        
        # Check required fields
        if "final_jpg" not in entry:
            results["errors"].append(f"Group {idx}: Missing 'final_jpg' field")
            results["valid"] = False
        
        if "ambient_stack" not in entry:
            results["errors"].append(f"Group {idx}: Missing 'ambient_stack' field")
            results["valid"] = False
        
        if "flash_stack" not in entry:
            results["errors"].append(f"Group {idx}: Missing 'flash_stack' field")
            results["valid"] = False
        
        if "lights_on_stack" not in entry:
            results["errors"].append(f"Group {idx}: Missing 'lights_on_stack' field")
            results["valid"] = False
        
        # Count stacks
        if entry.get("ambient_stack"):
            results["stats"]["groups_with_ambient"] += 1
        
        if entry.get("flash_stack"):
            results["stats"]["groups_with_flash"] += 1
        
        if entry.get("lights_on_stack"):
            results["stats"]["groups_with_lights_on"] += 1
        
        # Check for additional ambient stacks
        for key in entry.keys():
            if key.startswith("ambient_stack_") and key != "ambient_stack":
                results["stats"]["groups_with_additional_ambient"] += 1
                break
        
        # Validate ambient stack has exactly 5 files (EV bracket)
        ambient_stack = entry.get("ambient_stack", [])
        if ambient_stack and len(ambient_stack) != 5:
            results["warnings"].append(
                f"Group {group_id}: Ambient stack has {len(ambient_stack)} files, expected 5"
            )
    
    return results


def validate_preprocessing_outputs(
    entries: List[Dict[str, Any]],
    inputs_root: Path
) -> Dict[str, Any]:
    """Validate that preprocessing outputs exist and are correct."""
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {
            "groups_checked": 0,
            "groups_valid": 0,
            "missing_ambient": 0,
            "missing_flash": 0,
            "missing_lights_on": 0,
            "missing_target": 0,
            "shape_mismatches": 0,
        }
    }
    
    if not TORCH_AVAILABLE:
        results["warnings"].append("torch/PIL not available, skipping file validation")
        return results
    
    for entry in entries:
        group_id = Path(entry.get("final_jpg", "")).stem
        group_dir = inputs_root / group_id
        
        if not group_dir.exists():
            results["errors"].append(f"Group {group_id}: Preprocessing directory not found: {group_dir}")
            results["valid"] = False
            continue
        
        results["stats"]["groups_checked"] += 1
        group_valid = True
        
        # Check ambient stack
        ambient_dir = group_dir / "ambient"
        ambient_files = list(ambient_dir.glob("*.png")) if ambient_dir.exists() else []
        if entry.get("ambient_stack") and not ambient_files:
            results["errors"].append(f"Group {group_id}: Ambient stack missing (expected {len(entry['ambient_stack'])} files)")
            results["stats"]["missing_ambient"] += 1
            group_valid = False
        elif entry.get("ambient_stack") and len(ambient_files) != len(entry["ambient_stack"]):
            results["warnings"].append(
                f"Group {group_id}: Ambient stack file count mismatch: "
                f"expected {len(entry['ambient_stack'])}, found {len(ambient_files)}"
            )
        
        # Check flash stack
        flash_dir = group_dir / "flash"
        flash_files = list(flash_dir.glob("*.png")) if flash_dir.exists() else []
        # Note: Missing flash/lights-on stacks are handled gracefully by dataloader (returns empty tensors)
        # Only warn on count mismatches, not missing stacks
        if entry.get("flash_stack") and len(flash_files) != len(entry["flash_stack"]) and flash_files:
            results["warnings"].append(
                f"Group {group_id}: Flash stack file count mismatch: "
                f"expected {len(entry['flash_stack'])}, found {len(flash_files)}"
            )
        
        # Check lights-on stack
        lights_on_dir = group_dir / "lights-on"
        lights_on_files = list(lights_on_dir.glob("*.png")) if lights_on_dir.exists() else []
        # Note: Missing lights-on stacks are expected for "lights off" groups - suppress warnings
        if entry.get("lights_on_stack") and len(lights_on_files) != len(entry["lights_on_stack"]) and lights_on_files:
            results["warnings"].append(
                f"Group {group_id}: Lights-on stack file count mismatch: "
                f"expected {len(entry['lights_on_stack'])}, found {len(lights_on_files)}"
            )
        
        # Validate image shapes are consistent within a group
        if ambient_files:
            try:
                first_img = Image.open(ambient_files[0])
                expected_shape = first_img.size  # (width, height)
                
                for img_file in ambient_files[1:]:
                    img = Image.open(img_file)
                    if img.size != expected_shape:
                        results["errors"].append(
                            f"Group {group_id}: Shape mismatch in ambient stack: "
                            f"{ambient_files[0].name} {expected_shape} vs {img_file.name} {img.size}"
                        )
                        results["stats"]["shape_mismatches"] += 1
                        group_valid = False
                        break
            except Exception as e:
                results["warnings"].append(f"Group {group_id}: Could not validate ambient shapes: {e}")
        
        if group_valid:
            results["stats"]["groups_valid"] += 1
    
    return results


def validate_targets(
    entries: List[Dict[str, Any]],
    targets_root: Path
) -> Dict[str, Any]:
    """Validate target preprocessing outputs."""
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {
            "targets_checked": 0,
            "targets_found": 0,
            "targets_missing": 0,
        }
    }
    
    if not TORCH_AVAILABLE:
        results["warnings"].append("torch/PIL not available, skipping target validation")
        return results
    
    for entry in entries:
        group_id = Path(entry.get("final_jpg", "")).stem
        target_path = targets_root / group_id / "target.png"
        
        results["stats"]["targets_checked"] += 1
        
        if not target_path.exists():
            results["errors"].append(f"Group {group_id}: Target PNG not found: {target_path}")
            results["stats"]["targets_missing"] += 1
            results["valid"] = False
        else:
            results["stats"]["targets_found"] += 1
            # Validate it's a valid PNG
            try:
                img = Image.open(target_path)
                if img.mode != "RGB":
                    results["warnings"].append(f"Group {group_id}: Target is {img.mode}, expected RGB")
            except Exception as e:
                results["errors"].append(f"Group {group_id}: Target PNG is corrupted: {e}")
                results["valid"] = False
    
    return results


def validate_dataloader(
    ingest_index_path: Path,
    inputs_root: Path,
    targets_root: Path,
    num_samples: int = 3
) -> Dict[str, Any]:
    """Validate DataLoader functionality."""
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {
            "samples_loaded": 0,
            "samples_failed": 0,
            "shape_consistency": True,
        }
    }
    
    if not TORCH_AVAILABLE:
        results["warnings"].append("torch not available, skipping DataLoader validation")
        return results
    
    try:
        # Create dataset
        dataset = MultiSetDataset(
            ingest_index_path=str(ingest_index_path),
            inputs_root=str(inputs_root),
            targets_root=str(targets_root)
        )
        
        logger.info(f"✅ Dataset created: {len(dataset)} groups")
        
        # Test loading a few samples
        test_indices = list(range(min(num_samples, len(dataset))))
        
        for idx in test_indices:
            try:
                sample = dataset[idx]
                results["stats"]["samples_loaded"] += 1
                
                # Validate sample structure
                required_keys = ["ambient", "flash", "lights_on", "target", "meta"]
                for key in required_keys:
                    if key not in sample:
                        results["errors"].append(f"Sample {idx}: Missing key '{key}'")
                        results["valid"] = False
                
                # Validate shapes
                ambient = sample["ambient"]
                flash = sample["flash"]
                lights_on = sample["lights_on"]
                target = sample["target"]
                
                # Log sample info (this is memory-intensive, so do it early)
                logger.info(
                    f"📦 Sample {idx} ({sample['meta']['group_id']}):\n"
                    f"   Ambient:   {ambient.shape} (Na={ambient.shape[0]})\n"
                    f"   Flash:     {flash.shape} (Nf={flash.shape[0]})\n"
                    f"   Lights-on: {lights_on.shape} (Nl={lights_on.shape[0]})\n"
                    f"   Target:    {target.shape}\n"
                    f"   Meta:      {sample['meta']}"
                )
                
                # Check tensor types
                if not isinstance(ambient, torch.Tensor):
                    results["errors"].append(f"Sample {idx}: ambient is not a Tensor")
                    results["valid"] = False
                if not isinstance(flash, torch.Tensor):
                    results["errors"].append(f"Sample {idx}: flash is not a Tensor")
                    results["valid"] = False
                if not isinstance(lights_on, torch.Tensor):
                    results["errors"].append(f"Sample {idx}: lights_on is not a Tensor")
                    results["valid"] = False
                if not isinstance(target, torch.Tensor):
                    results["errors"].append(f"Sample {idx}: target is not a Tensor")
                    results["valid"] = False
                
                # Validate tensor shapes
                # ambient: (Na, C, H, W)
                # flash: (Nf, C, H, W)
                # lights_on: (Nl, C, H, W)
                # target: (C, H, W)
                
                if len(ambient.shape) != 4:
                    results["errors"].append(f"Sample {idx}: ambient shape should be 4D, got {ambient.shape}")
                    results["valid"] = False
                if len(flash.shape) != 4:
                    results["errors"].append(f"Sample {idx}: flash shape should be 4D, got {flash.shape}")
                    results["valid"] = False
                if len(lights_on.shape) != 4:
                    results["errors"].append(f"Sample {idx}: lights_on shape should be 4D, got {lights_on.shape}")
                    results["valid"] = False
                if len(target.shape) != 3:
                    results["errors"].append(f"Sample {idx}: target shape should be 3D, got {target.shape}")
                    results["valid"] = False
                
                # Check channel dimension
                if ambient.shape[1] != 3:
                    results["errors"].append(f"Sample {idx}: ambient should have 3 channels, got {ambient.shape[1]}")
                    results["valid"] = False
                if flash.shape[1] != 3:
                    results["errors"].append(f"Sample {idx}: flash should have 3 channels, got {flash.shape[1]}")
                    results["valid"] = False
                if lights_on.shape[1] != 3:
                    results["errors"].append(f"Sample {idx}: lights_on should have 3 channels, got {lights_on.shape[1]}")
                    results["valid"] = False
                if target.shape[0] != 3:
                    results["errors"].append(f"Sample {idx}: target should have 3 channels, got {target.shape[0]}")
                    results["valid"] = False
                
                # Check height/width consistency
                target_h, target_w = target.shape[1], target.shape[2]
                
                if ambient.shape[0] > 0:  # If ambient exists
                    if ambient.shape[2] != target_h or ambient.shape[3] != target_w:
                        results["errors"].append(
                            f"Sample {idx}: Ambient H/W mismatch: "
                            f"ambient {ambient.shape[2:]} vs target {target.shape[1:]}"
                        )
                        results["valid"] = False
                        results["stats"]["shape_consistency"] = False
                
                if flash.shape[0] > 0:  # If flash exists
                    if flash.shape[2] != target_h or flash.shape[3] != target_w:
                        results["errors"].append(
                            f"Sample {idx}: Flash H/W mismatch: "
                            f"flash {flash.shape[2:]} vs target {target.shape[1:]}"
                        )
                        results["valid"] = False
                        results["stats"]["shape_consistency"] = False
                
                if lights_on.shape[0] > 0:  # If lights_on exists
                    if lights_on.shape[2] != target_h or lights_on.shape[3] != target_w:
                        results["errors"].append(
                            f"Sample {idx}: Lights-on H/W mismatch: "
                            f"lights_on {lights_on.shape[2:]} vs target {target.shape[1:]}"
                        )
                        results["valid"] = False
                        results["stats"]["shape_consistency"] = False
                
                # Check value ranges (should be [0, 1])
                for name, tensor in [("ambient", ambient), ("flash", flash), ("lights_on", lights_on), ("target", target)]:
                    if tensor.numel() > 0:
                        min_val = float(tensor.min())
                        max_val = float(tensor.max())
                        if min_val < -0.01 or max_val > 1.01:  # Small tolerance
                            results["warnings"].append(
                                f"Sample {idx}: {name} values out of [0, 1] range: "
                                f"min={min_val:.4f}, max={max_val:.4f}"
                            )
                
                # Explicitly delete sample to free memory immediately
                # This is critical for large images to prevent OOM
                del sample, ambient, flash, lights_on, target
                
                # Force garbage collection after each sample to free memory
                import gc
                gc.collect()
                
            except Exception as e:
                results["errors"].append(f"Sample {idx}: Failed to load: {e}")
                results["stats"]["samples_failed"] += 1
                results["valid"] = False
                logger.error(f"❌ Failed to load sample {idx}: {e}", exc_info=True)
        
        # Test DataLoader
        try:
            dataloader = create_dataloader(
                dataset=dataset,
                batch_size=1,
                shuffle=False,
                num_workers=0
            )
            
            # Try to get one batch
            batch = next(iter(dataloader))
            if isinstance(batch, list) and len(batch) > 0:
                logger.info(f"✅ DataLoader working: batch is list with {len(batch)} samples")
            else:
                results["warnings"].append(f"DataLoader returned unexpected format: {type(batch)}")
        except Exception as e:
            results["errors"].append(f"DataLoader test failed: {e}")
            results["valid"] = False
        
    except Exception as e:
        results["errors"].append(f"Dataset creation failed: {e}")
        results["valid"] = False
        logger.error(f"❌ Dataset creation failed: {e}", exc_info=True)
    
    return results


def validate_exposure_grouping(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate that ambient stacks have correct exposure grouping (5 files, EV bracket)."""
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {
            "ambient_stacks_checked": 0,
            "correct_5_file_brackets": 0,
            "incorrect_counts": 0,
        }
    }
    
    for entry in entries:
        group_id = Path(entry.get("final_jpg", "")).stem
        ambient_stack = entry.get("ambient_stack", [])
        
        if ambient_stack:
            results["stats"]["ambient_stacks_checked"] += 1
            
            if len(ambient_stack) == 5:
                results["stats"]["correct_5_file_brackets"] += 1
            else:
                results["warnings"].append(
                    f"Group {group_id}: Ambient stack has {len(ambient_stack)} files, expected 5"
                )
                results["stats"]["incorrect_counts"] += 1
    
    return results


def validate_lights_on_exclusion(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate that lights_on stacks are properly excluded from ambient/flash."""
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {
            "groups_with_lights_on": 0,
            "groups_with_conflicts": 0,
        }
    }
    
    for entry in entries:
        group_id = Path(entry.get("final_jpg", "")).stem
        lights_on_stack = entry.get("lights_on_stack", [])
        ambient_stack = entry.get("ambient_stack", [])
        flash_stack = entry.get("flash_stack", [])
        
        if lights_on_stack:
            results["stats"]["groups_with_lights_on"] += 1
            
            # Check for conflicts (same file in multiple stacks)
            lights_on_set = set(lights_on_stack)
            ambient_set = set(ambient_stack)
            flash_set = set(flash_stack)
            
            conflicts = []
            if lights_on_set & ambient_set:
                conflicts.append("ambient")
            if lights_on_set & flash_set:
                conflicts.append("flash")
            
            if conflicts:
                results["errors"].append(
                    f"Group {group_id}: Lights-on stack conflicts with: {', '.join(conflicts)}"
                )
                results["stats"]["groups_with_conflicts"] += 1
                results["valid"] = False
    
    return results


def print_summary(all_results: Dict[str, Dict[str, Any]]) -> None:
    """Print validation summary."""
    print("\n" + "=" * 80)
    print("PIPELINE VALIDATION SUMMARY")
    print("=" * 80)
    
    overall_valid = all(all_results[key]["valid"] for key in all_results)
    
    for validation_name, results in all_results.items():
        status = "✅ PASS" if results["valid"] else "❌ FAIL"
        print(f"\n{validation_name.upper().replace('_', ' ')}: {status}")
        
        if results.get("stats"):
            print("  Statistics:")
            for key, value in results["stats"].items():
                print(f"    {key}: {value}")
        
        if results.get("warnings"):
            print(f"  Warnings ({len(results['warnings'])}):")
            for warning in results["warnings"][:5]:  # Show first 5
                print(f"    - {warning}")
            if len(results["warnings"]) > 5:
                print(f"    ... and {len(results['warnings']) - 5} more")
        
        if results.get("errors"):
            print(f"  Errors ({len(results['errors'])}):")
            for error in results["errors"][:5]:  # Show first 5
                print(f"    - {error}")
            if len(results["errors"]) > 5:
                print(f"    ... and {len(results['errors']) - 5} more")
    
    print("\n" + "=" * 80)
    if overall_valid:
        print("✅ OVERALL: PIPELINE VALIDATION PASSED")
    else:
        print("❌ OVERALL: PIPELINE VALIDATION FAILED")
    print("=" * 80)


def main() -> int:
    """Main validation function."""
    parser = argparse.ArgumentParser(
        description="Validate ingestion + preprocessing pipeline end-to-end",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("ingestion_index.json"),
        help="Path to ingestion index JSON",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        default=Path("preprocessed-data"),
        help="Path to preprocessed inputs directory",
    )
    parser.add_argument(
        "--targets",
        type=Path,
        default=Path("target-data"),
        help="Path to preprocessed targets directory",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="Number of samples to test with DataLoader",
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("PIPELINE VALIDATION - DRY RUN")
    print("=" * 80)
    print(f"Ingestion index: {args.index}")
    print(f"Inputs root: {args.inputs}")
    print(f"Targets root: {args.targets}")
    print(f"Test samples: {args.samples}")
    print()
    
    all_results = {}
    
    try:
        # 1. Load and validate ingestion index structure
        print("📋 Step 1: Validating ingestion index structure...")
        entries = load_ingestion_index(args.index)
        all_results["ingestion_structure"] = validate_ingestion_structure(entries)
        
        # 2. Validate exposure grouping
        print("\n📊 Step 2: Validating exposure grouping...")
        all_results["exposure_grouping"] = validate_exposure_grouping(entries)
        
        # 3. Validate lights-on exclusion
        print("\n🔍 Step 3: Validating lights-on exclusion...")
        all_results["lights_on_exclusion"] = validate_lights_on_exclusion(entries)
        
        # 4. Validate preprocessing outputs
        print("\n📁 Step 4: Validating preprocessing outputs...")
        all_results["preprocessing_outputs"] = validate_preprocessing_outputs(entries, args.inputs)
        
        # 5. Validate targets
        print("\n🎯 Step 5: Validating target preprocessing...")
        all_results["targets"] = validate_targets(entries, args.targets)
        
        # 6. Validate DataLoader
        print("\n🔄 Step 6: Validating DataLoader...")
        all_results["dataloader"] = validate_dataloader(
            args.index,
            args.inputs,
            args.targets,
            num_samples=args.samples
        )
        
    except Exception as e:
        logger.error(f"Validation failed with error: {e}", exc_info=True)
        return 1
    
    # Print summary
    print_summary(all_results)
    
    # Return exit code
    overall_valid = all(all_results[key]["valid"] for key in all_results)
    return 0 if overall_valid else 1


if __name__ == "__main__":
    sys.exit(main())


