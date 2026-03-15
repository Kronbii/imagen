"""
Main orchestration for target preprocessing.
"""

import logging
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np

from targets.utils import load_ingest_index, ensure_output_dir, get_group_id_from_entry
from targets.jpeg_loader import load_jpeg_with_icc
from targets.linearize import linearize_image
from targets.resize import resize_image
from targets.writer import write_png, write_group_manifest, write_global_manifest

logger = logging.getLogger(__name__)


def process_single_target(
    entry: Dict[str, Any],
    group_id: str,
    base_path: Path,
    output_dir: Path,
    config: Dict[str, Any],
    preprocess_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Process a single target JPEG.
    
    Args:
        entry: Entry from ingestion index
        group_id: Group identifier
        base_path: Base path for resolving relative JPEG paths
        output_dir: Output directory for this group
        config: Processing configuration
        
    Returns:
        Dictionary with processing results
    """
    result = {
        "group_id": group_id,
        "source_jpeg_path": None,
        "output_png_path": None,
        "success": False,
        "num_processed": 0,
        "num_failed": 0,
        "warnings": [],
        "errors": [],
        "metadata": {}
    }
    
    # Get final JPEG path
    final_jpg = entry.get("final_jpg")
    if not final_jpg:
        error_msg = f"No final_jpg found in entry for group {group_id}"
        logger.error(error_msg)
        result["errors"].append(error_msg)
        result["num_failed"] = 1
        return result
    
    result["source_jpeg_path"] = str(final_jpg)
    jpeg_path = Path(final_jpg)
    
    # Load JPEG
    logger.info(f"Processing target for group {group_id}: {final_jpg}")
    jpeg_array, load_metadata = load_jpeg_with_icc(jpeg_path, base_path)
    
    if jpeg_array is None:
        result["errors"].extend(load_metadata.get("errors", []))
        result["warnings"].extend(load_metadata.get("warnings", []))
        result["num_failed"] = 1
        return result
    
    result["metadata"]["load"] = load_metadata
    original_resolution = list(jpeg_array.shape[:2])
    
    # Linearize (remove encoding gamma)
    # This converts from display-referred (gamma-encoded) to scene-referred (linear) RGB
    # Preserves all artistic edits - only changes the representation, not the values
    icc_profile_used = load_metadata.get("icc_profile_used", "assumed_srgb")
    linear_image, linear_metadata = linearize_image(jpeg_array, icc_profile_used, load_metadata.copy())
    result["metadata"]["linearize"] = linear_metadata
    
    # NO NORMALIZATION FOR TARGETS
    # Per-image percentile normalization alters absolute brightness and is unsuitable for
    # final artistic ground truth. Targets are preserved in a fixed display-referred scale
    # to maintain artistic intent. The goal is to ensure targets represent the exact
    # desired output appearance, not a renormalized version.
    # 
    # Only clamp to [0, 1] to ensure valid numeric range without altering artistic values
    normalized_image = np.clip(linear_image, 0.0, 1.0)
    result["metadata"]["normalize"] = {
        "enabled": False,
        "scale": 1.0,
        "note": "Normalization disabled for targets - preserving exact artistic values in fixed display-referred scale"
    }
    
    # Optional resize
    resize_config = config.get("downscale", {})
    resize_enabled = resize_config.get("enabled", False)
    output_resolution = original_resolution
    
    if resize_enabled:
        max_dim = resize_config.get("max_dim", 2048)
        resample = resize_config.get("resample", "lanczos")
        normalized_image, resize_metadata = resize_image(normalized_image, max_dim, resample)
        result["metadata"]["resize"] = resize_metadata
        output_resolution = resize_metadata["output_resolution"]
    else:
        result["metadata"]["resize"] = {
            "downscale_applied": False,
            "original_resolution": original_resolution,
            "output_resolution": original_resolution
        }
    
    # Write PNG
    output_png_path = output_dir / "target.png"
    result["output_png_path"] = str(output_png_path)
    
    success = write_png(normalized_image, output_png_path)

    # Also copy target.png into the matching preprocessed-data group dir so that
    # every group folder contains both its input frames and the ground-truth target.
    if success and preprocess_out is not None:
        preprocess_group_dir = preprocess_out / group_id
        if preprocess_group_dir.is_dir():
            dest = preprocess_group_dir / "target.png"
            try:
                shutil.copy2(output_png_path, dest)
                logger.debug(f"Copied target.png → {dest}")
            except Exception as copy_err:
                logger.warning(f"Could not copy target to preprocessed-data dir: {copy_err}")

    if success:
        result["success"] = True
        result["num_processed"] = 1
        
        # Compile final metadata
        result["metadata"]["final"] = {
            "icc_profile_used": icc_profile_used,
            "icc_profile_name": load_metadata.get("icc_profile_name"),
            "normalization_enabled": False,
            "normalization_scale": 1.0,
            "downscale_applied": resize_enabled and result["metadata"]["resize"]["downscale_applied"],
            "original_resolution": original_resolution,
            "output_resolution": output_resolution
        }
        
        logger.info(f"✓ Successfully processed target for group {group_id}")
    else:
        result["num_failed"] = 1
        result["errors"].append(f"Failed to write PNG: {output_png_path}")
        logger.error(f"Failed to write PNG for group {group_id}")
    
    # Collect warnings and errors from all steps
    result["warnings"].extend(load_metadata.get("warnings", []))
    result["warnings"].extend(linear_metadata.get("warnings", []))
    
    return result


def process_targets_from_ingest(
    ingest_index_path: str,
    output_root: str,
    config: Dict[str, Any],
    workers: int = 1,
    preprocess_out: Optional[Path] = None,
) -> None:
    """
    Main preprocessing function for targets.
    
    Processes final edited JPEGs from ingestion index and outputs 16-bit linear PNGs.
    
    Args:
        ingest_index_path: Path to ingestion index JSON file
        output_root: Root directory for output
        config: Processing configuration dictionary
        workers: Number of worker processes (0 = sequential, >1 = parallel)
    """
    ingest_index = Path(ingest_index_path)
    output_root_path = Path(output_root)
    
    logger.info(f"Starting target preprocessing: input={ingest_index}, output={output_root_path}")
    
    # Ensure output directory exists
    ensure_output_dir(output_root_path)
    
    # Load ingestion index
    entries = load_ingest_index(ingest_index)
    
    # Get base path from config for resolving relative paths
    # JPEG paths in ingestion index are relative to root_dir/listing_folder
    base_path = Path(config.get("root_dir", "."))
    listing_folder = config.get("listing_folder_name", "")
    if listing_folder:
        base_path = base_path / listing_folder
    
    # Sort entries deterministically by final_jpg
    entries_sorted = sorted(entries, key=lambda e: e.get("final_jpg", ""))
    
    logger.info(f"Processing {len(entries_sorted)} groups")
    
    # Process groups
    global_data = {
        "num_groups": len(entries_sorted),
        "num_processed": 0,
        "num_failed": 0,
        "groups": [],
        "warnings": [],
        "errors": []
    }
    
    # Sequential processing (workers > 1 not implemented for simplicity)
    for idx, entry in enumerate(entries_sorted):
        group_id = get_group_id_from_entry(entry, idx)
        group_output_dir = output_root_path / group_id
        group_output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            group_result = process_single_target(
                entry,
                group_id,
                base_path,
                group_output_dir,
                config,
                preprocess_out=preprocess_out,
            )
            
            global_data["groups"].append(group_result)
            
            # Update statistics
            if group_result["success"]:
                global_data["num_processed"] += group_result["num_processed"]
            else:
                global_data["num_failed"] += group_result["num_failed"]
            
            global_data["warnings"].extend(group_result.get("warnings", []))
            global_data["errors"].extend(group_result.get("errors", []))
            
            # Write per-group manifest
            write_group_manifest(group_id, group_output_dir, group_result)
            
        except Exception as e:
            logger.error(f"Error processing group {group_id}: {e}", exc_info=True)
            global_data["errors"].append(f"Group {group_id}: {e}")
            global_data["num_failed"] += 1
    
    # Write global manifest
    write_global_manifest(output_root_path, global_data)
    
    # Log summary
    logger.info(
        f"Target preprocessing complete: "
        f"groups={global_data['num_groups']}, "
        f"processed={global_data['num_processed']}, "
        f"failed={global_data['num_failed']}"
    )
    
    # Show summary in console
    try:
        progress = logging.getLogger("progress")
        progress.info(f"\nSummary:")
        progress.info(f"  Groups processed: {global_data['num_groups']}")
        progress.info(f"  Targets processed: {global_data['num_processed']}")
        progress.info(f"  Targets failed: {global_data['num_failed']}")
        
        if global_data["errors"]:
            progress.warning(f"  ⚠️  {len(global_data['errors'])} errors occurred (see log file for details)")
        elif global_data["warnings"]:
            progress.warning(f"  ⚠️  {len(global_data['warnings'])} warnings (see log file for details)")
        else:
            progress.info("  ✅ No errors or warnings")
    except:
        # If progress logger doesn't exist, just use regular logger
        if global_data["errors"]:
            logger.error(f"Target preprocessing completed with {len(global_data['errors'])} errors.")
        elif global_data["warnings"]:
            logger.warning(f"Target preprocessing completed with {len(global_data['warnings'])} warnings.")
        else:
            logger.info("Target preprocessing completed successfully with no errors or warnings.")

