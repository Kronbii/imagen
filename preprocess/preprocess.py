"""
Main preprocessing orchestration module.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import numpy as np

from preprocess.utils import load_ingest_json, transform_ingest_to_groups, ensure_output_dir
from preprocess.decoder import decode_raw_to_linear
from preprocess.lens_correction import apply_lens_correction
from preprocess.normalize import normalize_set
from preprocess.writer import write_png, write_group_manifest, write_global_manifest

logger = logging.getLogger(__name__)


def process_single_raw(
    raw_path: Path,
    raw_metadata: Dict[str, Any],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Process a single RAW file.
    
    Args:
        raw_path: Path to RAW file
        raw_metadata: EXIF metadata for the RAW file
        config: Processing configuration
        
    Returns:
        Dictionary with processing results
    """
    result = {
        "raw_path": str(raw_path),
        "success": False,
        "image": None,
        "metadata": {},
        "warnings": [],
        "errors": []
    }
    
    try:
        # Decode RAW to linear
        image, decode_metadata = decode_raw_to_linear(
            raw_path,
            use_camera_wb=config.get("wb", {}).get("mode", "camera") == "camera"
        )
        
        if image is None:
            result["errors"].extend(decode_metadata.get("errors", []))
            result["warnings"].extend(decode_metadata.get("warnings", []))
            return result
        
        result["metadata"]["decode"] = decode_metadata
        result["warnings"].extend(decode_metadata.get("warnings", []))
        
        # Apply lens correction if enabled
        if config.get("lensfun", {}).get("enabled", True):
            image, lens_metadata = apply_lens_correction(
                image,
                raw_path,
                exif_metadata=raw_metadata
            )
            result["metadata"]["lens_correction"] = lens_metadata
            result["warnings"].extend(lens_metadata.get("warnings", []))
            if lens_metadata.get("errors"):
                result["errors"].extend(lens_metadata.get("errors", []))
        
        result["image"] = image
        result["success"] = True
        
    except Exception as e:
        error_msg = f"Unexpected error processing {raw_path}: {e}"
        logger.error(error_msg, exc_info=True)
        result["errors"].append(error_msg)
    
    return result


def process_group_set(
    group_id: str,
    set_name: str,
    set_items: List[Dict[str, Any]],
    output_dir: Path,
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Process all RAW files in a set and write output PNGs.
    
    Args:
        group_id: Group identifier
        set_name: Set name (ambient/flash/lights_on)
        set_items: List of items with path and metadata
        output_dir: Group output directory
        config: Processing configuration
        
    Returns:
        Dictionary with set processing results
    """
    # Files land directly in the group dir, named {set_name}_{idx:03d}.png
    # e.g. ambient_000.png, flash_000.png, lights_on_000.png
    output_dir.mkdir(parents=True, exist_ok=True)

    set_result = {
        "set_name": set_name,
        "num_processed": 0,
        "num_failed": 0,
        "images": [],
        "warnings": [],
        "errors": []
    }
    
    if not set_items:
        logger.debug(f"Group {group_id}, set {set_name}: empty set, skipping")
        return set_result
    
    # Memory-efficient processing: two-pass approach
    # Pass 1: Compute normalization scale by processing images one at a time
    # Pass 2: Re-process images, apply normalization, and write immediately
    
    import gc
    
    # Check if normalization is enabled
    norm_enabled = config.get("exposure_norm", {}).get("enabled", True)
    norm_config = config.get("exposure_norm", {})
    
    # Pass 1: Compute normalization scale (if enabled)
    scale = 1.0
    norm_metadata = {"enabled": False}
    
    if norm_enabled and len(set_items) > 0:
        # Process images one at a time to collect statistics
        logger.debug(f"Computing normalization scale for {len(set_items)} images (pass 1)")
        all_pixel_values = []
        
        for item in set_items:
            raw_path = item["path"]
            raw_metadata = item.get("metadata", {})
            
            # Process RAW file
            result = process_single_raw(raw_path, raw_metadata, config)
            
            if result["success"] and result["image"] is not None:
                # Collect pixel values for percentile computation
                img = result["image"]
                # Sample pixels to reduce memory (use every 10th pixel)
                sampled = img[::10, ::10, :].flatten()
                all_pixel_values.append(sampled)
                # Free image memory immediately
                del result["image"]
                del img
            else:
                set_result["errors"].extend(result.get("errors", []))
                set_result["warnings"].extend(result.get("warnings", []))
            
            # Force garbage collection
            gc.collect()
        
        if all_pixel_values:
            # Compute percentile from sampled pixels
            combined = np.concatenate(all_pixel_values)
            del all_pixel_values
            gc.collect()
            
            percentile_val = norm_config.get("percentile", 99.0)
            target_val = norm_config.get("target", 0.95)
            p_value = np.percentile(combined, percentile_val)
            del combined
            gc.collect()
            
            if p_value > 0:
                scale = target_val / p_value
                norm_metadata = {
                    "enabled": True,
                    "percentile": percentile_val,
                    "target": target_val,
                    "scale": float(scale),
                    "num_images": len(set_items),
                    "note": "Computed from sampled pixels for memory efficiency"
                }
                logger.debug(f"Normalization scale: {scale:.4f} (percentile {percentile_val}% = {p_value:.4f})")
            else:
                logger.warning(f"Percentile {percentile_val}% value is {p_value}, using scale 1.0")
                scale = 1.0
    
    set_result["metadata"] = {"normalization": norm_metadata}
    
    # Pass 2: Process images one at a time, apply normalization, write immediately
    logger.debug(f"Processing and writing {len(set_items)} images (pass 2)")
    frame_idx = 0
    
    for idx, item in enumerate(set_items):
        raw_path = item["path"]
        raw_metadata = item.get("metadata", {})
        
        logger.debug(f"Processing {raw_path.name} (group={group_id}, set={set_name}, idx={idx})")
        
        # Process RAW file
        result = process_single_raw(raw_path, raw_metadata, config)
        
        if result["success"] and result["image"] is not None:
            # Check for invalid values before normalization
            if np.any(~np.isfinite(result["image"])):
                logger.warning(
                    f"Found invalid values (NaN/inf) in image for {raw_path.name} before normalization. "
                    "Replacing with 0."
                )
                result["image"] = np.nan_to_num(result["image"], nan=0.0, posinf=1.0, neginf=0.0)
            
            # Apply normalization if enabled
            if norm_enabled:
                result["image"] = result["image"] * scale
                # Check for invalid values after normalization
                if np.any(~np.isfinite(result["image"])):
                    logger.warning(
                        f"Found invalid values after normalization for {raw_path.name}. "
                        "Replacing with clamped values."
                    )
                    result["image"] = np.nan_to_num(result["image"], nan=0.0, posinf=1.0, neginf=0.0)
                # Clamp to [0, 1] after normalization (normalization can push values > 1.0)
                result["image"] = np.clip(result["image"], 0.0, 1.0)
            
            # Write PNG immediately
            frame_name = f"{set_name}_{frame_idx:03d}.png"
            output_path = output_dir / frame_name
            
            success = write_png(result["image"], output_path)
            
            if success:
                set_result["num_processed"] += 1
                set_result["images"].append({
                    "frame": frame_name,
                    "raw_path": result["raw_path"],
                    "metadata": result.get("metadata", {})
                })
                frame_idx += 1
            else:
                set_result["num_failed"] += 1
                set_result["errors"].append(f"Failed to write PNG for {result['raw_path']}")
            
            # Free image memory immediately
            del result["image"]
        else:
            set_result["num_failed"] += 1
            set_result["errors"].extend(result.get("errors", []))
            set_result["warnings"].extend(result.get("warnings", []))
        
        # Force garbage collection after each image
        gc.collect()
    
    logger.info(
        f"Group {group_id}, set {set_name}: "
        f"processed={set_result['num_processed']}, failed={set_result['num_failed']}"
    )
    
    # Show progress in console for each set
    try:
        progress = logging.getLogger("progress")
        if set_result['num_failed'] > 0:
            progress.warning(f"  {group_id}/{set_name}: {set_result['num_processed']} processed, {set_result['num_failed']} failed")
        else:
            progress.info(f"  {group_id}/{set_name}: {set_result['num_processed']} processed")
    except:
        pass
    
    return set_result


def process_group(
    group_id: str,
    group_data: Dict[str, Any],
    output_root: Path,
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Process a single group.
    
    Args:
        group_id: Group identifier
        group_data: Group data with sets
        output_root: Root output directory
        config: Processing configuration
        
    Returns:
        Dictionary with group processing results
    """
    group_output_dir = output_root / group_id
    group_output_dir.mkdir(parents=True, exist_ok=True)
    
    group_result = {
        "group_id": group_id,
        "sets": {}
    }
    
    # Process each set
    for set_name in ["ambient", "flash", "lights_on"]:
        set_items = group_data.get("sets", {}).get(set_name, [])
        
        set_result = process_group_set(
            group_id,
            set_name,
            set_items,
            group_output_dir,
            config
        )
        
        group_result["sets"][set_name] = set_result
    
    # Write group manifest
    write_group_manifest(group_id, group_output_dir, group_result)
    
    return group_result


def preprocess_from_json(
    input_json_path: str,
    output_root: str,
    config: Dict[str, Any],
    workers: int = 0
) -> None:
    """
    Main preprocessing function.
    
    Processes RAW files from ingest JSON and outputs 16-bit linear PNGs.
    
    Args:
        input_json_path: Path to ingest JSON file
        output_root: Root directory for output
        config: Processing configuration dictionary
        workers: Number of worker processes (0 = use all CPUs)
    """
    input_json = Path(input_json_path)
    output_root_path = Path(output_root)
    
    logger.info(f"Starting preprocessing: input={input_json}, output={output_root_path}")
    
    # Ensure output directory exists
    ensure_output_dir(output_root_path)
    
    # Load and transform ingest JSON
    ingest_data = load_ingest_json(input_json)
    
    # Try to find metadata JSON file (same directory, same name with _metadata suffix)
    metadata_json_path = input_json.parent / (input_json.stem + "_metadata.json")
    if not metadata_json_path.exists():
        # Try alternative location
        metadata_json_path = input_json.parent / "ingestion_metadata.json"
    
    groups = transform_ingest_to_groups(
        ingest_data, 
        metadata_json_path if metadata_json_path.exists() else None,
        config
    )
    
    logger.info(f"Loaded {len(groups)} groups from ingest JSON")
    
    # Determine number of workers
    # Default to sequential processing to avoid OOM issues
    # Parallel processing can be enabled explicitly but uses more memory
    if workers == 0:
        workers = 1  # Default to sequential to avoid OOM
    
    # Process groups
    global_data = {
        "num_groups": len(groups),
        "num_processed": 0,
        "num_failed": 0,
        "groups": [],
        "warnings": [],
        "errors": []
    }
    
    # Only use parallel processing if explicitly requested (workers > 1)
    # and we have multiple groups
    if workers > 1 and len(groups) > 1:
        # Parallel processing
        logger.info(f"Processing {len(groups)} groups with {workers} workers")
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(process_group, group_id, group_data, output_root_path, config): group_id
                for group_id, group_data in groups.items()
            }
            
            for future in as_completed(futures):
                group_id = futures[future]
                try:
                    group_result = future.result()
                    global_data["groups"].append(group_result)
                    
                    # Update statistics
                    for set_result in group_result["sets"].values():
                        global_data["num_processed"] += set_result["num_processed"]
                        global_data["num_failed"] += set_result["num_failed"]
                        global_data["warnings"].extend(set_result.get("warnings", []))
                        global_data["errors"].extend(set_result.get("errors", []))
                        
                except Exception as e:
                    logger.error(f"Error processing group {group_id}: {e}", exc_info=True)
                    global_data["errors"].append(f"Group {group_id}: {e}")
                    global_data["num_failed"] += 1
    else:
        # Sequential processing
        logger.info(f"Processing {len(groups)} groups sequentially")
        for group_id, group_data in groups.items():
            try:
                group_result = process_group(group_id, group_data, output_root_path, config)
                global_data["groups"].append(group_result)
                
                # Update statistics
                for set_result in group_result["sets"].values():
                    global_data["num_processed"] += set_result["num_processed"]
                    global_data["num_failed"] += set_result["num_failed"]
                    global_data["warnings"].extend(set_result.get("warnings", []))
                    global_data["errors"].extend(set_result.get("errors", []))
                    
            except Exception as e:
                logger.error(f"Error processing group {group_id}: {e}", exc_info=True)
                global_data["errors"].append(f"Group {group_id}: {e}")
                global_data["num_failed"] += 1
    
    # Write global manifest
    write_global_manifest(output_root_path, global_data)
    
    # Log summary to file
    logger.info(
        f"Preprocessing complete: "
        f"groups={global_data['num_groups']}, "
        f"processed={global_data['num_processed']}, "
        f"failed={global_data['num_failed']}"
    )
    
    # Show summary in console
    try:
        progress = logging.getLogger("progress")
        progress.info(f"\nSummary:")
        progress.info(f"  Groups processed: {global_data['num_groups']}")
        progress.info(f"  Images processed: {global_data['num_processed']}")
        progress.info(f"  Images failed: {global_data['num_failed']}")
        
        if global_data["errors"]:
            logger.error(f"Preprocessing completed with {len(global_data['errors'])} errors.")
            progress.warning(f"  ⚠️  {len(global_data['errors'])} errors occurred (see log file for details)")
        elif global_data["warnings"]:
            logger.warning(f"Preprocessing completed with {len(global_data['warnings'])} warnings.")
            progress.warning(f"  ⚠️  {len(global_data['warnings'])} warnings (see log file for details)")
        else:
            logger.info("Preprocessing completed successfully with no errors or warnings.")
            progress.info("  ✅ No errors or warnings")
    except:
        # If progress logger doesn't exist, just use regular logger
        if global_data["errors"]:
            logger.error(f"Preprocessing completed with {len(global_data['errors'])} errors.")
        elif global_data["warnings"]:
            logger.warning(f"Preprocessing completed with {len(global_data['warnings'])} warnings.")
        else:
            logger.info("Preprocessing completed successfully with no errors or warnings.")

