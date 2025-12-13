"""
Lens correction module using lensfun.

Applies distortion, chromatic aberration, and vignetting correction.
"""

from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import logging
import numpy as np
import rawpy

try:
    import lensfunpy
    LENSFUN_AVAILABLE = True
except ImportError:
    LENSFUN_AVAILABLE = False
    lensfunpy = None

logger = logging.getLogger(__name__)


def apply_lens_correction(
    image: np.ndarray,
    raw_path: Path,
    exif_metadata: Optional[Dict[str, Any]] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Apply lens correction using lensfun.
    
    Corrections applied:
    - Distortion correction
    - Chromatic aberration correction
    - Vignetting correction
    
    Args:
        image: Linear RGB image array, shape (H, W, 3), dtype float32
        raw_path: Path to RAW file (for metadata extraction)
        exif_metadata: Optional EXIF metadata dict with camera/lens info
        
    Returns:
        Tuple of (corrected_image, correction_metadata)
        - corrected_image: Corrected image array (same shape and dtype)
        - correction_metadata: Dictionary with correction info and warnings
        
    If lensfun is unavailable or correction fails, returns original image with warning.
    """
    metadata = {
        "lensfun_available": LENSFUN_AVAILABLE,
        "correction_applied": False,
        "warnings": [],
        "errors": [],
        "camera_info": {},
        "lens_info": {}
    }
    
    if not LENSFUN_AVAILABLE:
        metadata["warnings"].append("lensfunpy not available (likely Windows platform)")
        return image, metadata
    
    try:
        # Extract camera and lens info from RAW file using rawpy
        camera_make = None
        camera_model = None
        lens_make = None
        lens_model = None
        focal_length = None
        aperture = None
        
        try:
            with rawpy.imread(str(raw_path)) as raw:
                # Try multiple methods to get camera make/model
                # Method 1: Direct attributes (rawpy 0.x style)
                if hasattr(raw, 'camera_make'):
                    camera_make = raw.camera_make
                if hasattr(raw, 'camera_model'):
                    camera_model = raw.camera_model
                
                # Method 2: Through metadata object
                if (not camera_make or not camera_model) and hasattr(raw, 'metadata'):
                    if hasattr(raw.metadata, 'camera_make'):
                        camera_make = camera_make or raw.metadata.camera_make
                    if hasattr(raw.metadata, 'camera_model'):
                        camera_model = camera_model or raw.metadata.camera_model
                
                # Method 3: Try to get from color_desc or other attributes
                # Some cameras store this in color_desc
                if not camera_make and hasattr(raw, 'color_desc'):
                    color_desc = raw.color_desc
                    # color_desc might contain camera info in some formats
                    if isinstance(color_desc, bytes):
                        color_desc = color_desc.decode('utf-8', errors='ignore')
                    # This is a fallback - most cameras don't store it here
                
                # Get lens info
                if hasattr(raw, 'lens_make'):
                    lens_make = raw.lens_make
                if hasattr(raw, 'lens_model'):
                    lens_model = raw.lens_model
                if hasattr(raw, 'focal_length'):
                    focal_length = raw.focal_length
                if hasattr(raw, 'aperture'):
                    aperture = raw.aperture
                
                # Also try through metadata object
                if hasattr(raw, 'metadata'):
                    if not lens_make and hasattr(raw.metadata, 'lens_make'):
                        lens_make = raw.metadata.lens_make
                    if not lens_model and hasattr(raw.metadata, 'lens_model'):
                        lens_model = raw.metadata.lens_model
                    if not focal_length and hasattr(raw.metadata, 'focal_length'):
                        focal_length = raw.metadata.focal_length
                    if not aperture and hasattr(raw.metadata, 'aperture'):
                        aperture = raw.metadata.aperture
                
                # Get aperture from EXIF metadata if available (we know this works)
                if exif_metadata and not aperture:
                    aperture_val = exif_metadata.get('aperture', {}).get('value')
                    if aperture_val:
                        aperture = float(aperture_val)
                
                # Try to extract from EXIF using exifread as fallback
                # This requires reading the file again but might have more info
                if not camera_make or not camera_model:
                    try:
                        import exifread
                        with open(raw_path, 'rb') as f:
                            tags = exifread.process_file(f, details=False)
                            if not camera_make and 'Image Make' in tags:
                                camera_make = str(tags['Image Make']).strip()
                            if not camera_model and 'Image Model' in tags:
                                camera_model = str(tags['Image Model']).strip()
                            if not focal_length and 'EXIF FocalLength' in tags:
                                try:
                                    focal_length = float(tags['EXIF FocalLength'].values[0])
                                except:
                                    pass
                            if not lens_make and 'EXIF LensMake' in tags:
                                lens_make = str(tags['EXIF LensMake']).strip()
                            if not lens_model and 'EXIF LensModel' in tags:
                                lens_model = str(tags['EXIF LensModel']).strip()
                    except ImportError:
                        pass  # exifread not available
                    except Exception as e:
                        logger.debug(f"Could not extract from EXIF using exifread: {e}")
                        
        except Exception as e:
            logger.debug(f"Could not extract metadata from RAW file {raw_path}: {e}")
        
        metadata["camera_info"] = {
            "make": camera_make,
            "model": camera_model
        }
        metadata["lens_info"] = {
            "make": lens_make,
            "model": lens_model,
            "focal_length": focal_length,
            "aperture": aperture
        }
        
        logger.debug(
            f"Lens correction metadata for {raw_path.name}: "
            f"camera={camera_make} {camera_model}, "
            f"lens={lens_make} {lens_model}, "
            f"focal={focal_length}mm, aperture={aperture}"
        )
        
        # Check if we have minimum required info
        if not camera_make or not camera_model:
            metadata["warnings"].append(
                f"Missing camera make/model (make={camera_make}, model={camera_model}). "
                "Cannot apply lens correction."
            )
            logger.debug(f"Skipping lens correction for {raw_path.name}: missing camera info")
            return image, metadata
        
        if not focal_length:
            metadata["warnings"].append(
                "Missing focal length. Cannot apply lens correction."
            )
            logger.debug(f"Skipping lens correction for {raw_path.name}: missing focal length")
            return image, metadata
        
        # Initialize lensfun database and modifier
        db = lensfunpy.Database()
        
        # Find camera
        cameras = db.find_cameras(camera_make, camera_model)
        if not cameras:
            metadata["warnings"].append(
                f"Camera not found in lensfun database: {camera_make} {camera_model}"
            )
            return image, metadata
        
        camera = cameras[0]
        metadata["camera_info"]["found_in_db"] = True
        logger.debug(f"Found camera in database: {camera_make} {camera_model}")
        
        # Find lens (if lens make/model available, use it; otherwise search by focal length)
        lenses = []
        
        # Try to infer lens make from camera make if missing
        if not lens_make and camera_make:
            lens_make = camera_make
            logger.debug(f"Inferred lens make from camera: {lens_make}")
        
        # Try to infer lens make from lens model (e.g., "FE" prefix indicates Sony)
        if not lens_make and lens_model:
            if "FE" in lens_model.upper() or lens_model.upper().startswith("FE "):
                lens_make = "Sony"
                logger.debug(f"Inferred lens make 'Sony' from FE mount in model: {lens_model}")
            elif "E " in lens_model.upper() or lens_model.upper().startswith("E "):
                lens_make = "Sony"
                logger.debug(f"Inferred lens make 'Sony' from E mount in model: {lens_model}")
        
        # Try multiple search strategies
        if lens_make and lens_model:
            # Strategy 1: Exact match with make and model
            lenses = db.find_lenses(camera, lens_make, lens_model)
            logger.debug(f"Searching for lens: {lens_make} {lens_model}")
        
        if not lenses and lens_model:
            # Strategy 2: Try without make (some lenses in DB don't have make)
            try:
                lenses = db.find_lenses(camera, "", lens_model)
                logger.debug(f"Trying lens search without make: {lens_model}")
            except:
                pass
        
        if not lenses and lens_model:
            # Strategy 3: Try with just the model name, removing common prefixes
            # Sony FE lenses might be listed as just "FE 16-35mm F4 G" or "16-35mm F4 G"
            model_variants = [lens_model]
            if lens_model.startswith("FE "):
                model_variants.append(lens_model[3:])  # Remove "FE " prefix
            if "PZ" in lens_model:
                model_variants.append(lens_model.replace("PZ ", "").replace(" PZ", ""))  # Remove PZ
            # Try extracting just the focal length and aperture (e.g., "16-35mm F4")
            if "mm" in lens_model:
                parts = lens_model.split()
                for i, part in enumerate(parts):
                    if "mm" in part:
                        # Try "16-35mm F4" format - look for F-number in next parts
                        variant = part
                        for j in range(i+1, min(i+3, len(parts))):
                            if "F" in parts[j] or "f/" in parts[j] or parts[j].startswith("F"):
                                variant = f"{part} {parts[j]}"
                                break
                        if variant not in model_variants and variant != lens_model:
                            model_variants.append(variant)
            
            for variant in model_variants:
                if variant != lens_model:  # Don't repeat the original
                    try:
                        if lens_make:
                            lenses = db.find_lenses(camera, lens_make, variant)
                        else:
                            lenses = db.find_lenses(camera, "", variant)
                        if lenses:
                            logger.debug(f"Found lens with variant name: {variant}")
                            break
                    except:
                        pass
        
        if not lenses:
            # Last resort: try to find a similar lens by focal length range
            # This is useful when the exact lens model isn't in the database
            # but a similar lens with the same focal length range exists
            logger.debug(f"Exact lens not found, trying to find similar lens by focal length ({focal_length}mm)")
            
            try:
                # Get all lenses for this camera and find one with matching focal length
                all_lenses = db.find_lenses(camera, lens_make or "", "")
                if all_lenses:
                    # Find lenses with matching focal length
                    matching_lenses = []
                    for candidate_lens in all_lenses:
                        # Check if focal length matches (within the lens's range)
                        # lensfunpy lenses have min_focal and max_focal attributes
                        try:
                            if hasattr(candidate_lens, 'min_focal') and hasattr(candidate_lens, 'max_focal'):
                                if candidate_lens.min_focal <= focal_length <= candidate_lens.max_focal:
                                    matching_lenses.append(candidate_lens)
                        except:
                            pass
                    
                    if matching_lenses:
                        # Use the first matching lens (prefer Sony lenses if available)
                        sony_lenses = [l for l in matching_lenses if 'sony' in str(l).lower()]
                        if sony_lenses:
                            lenses = [sony_lenses[0]]
                            logger.info(
                                f"Using similar lens for {raw_path.name}: {lenses[0]} "
                                f"(original: {lens_model})"
                            )
                            metadata["warnings"].append(
                                f"Exact lens '{lens_model}' not found, using similar lens: {lenses[0]}"
                            )
                        else:
                            lenses = [matching_lenses[0]]
                            logger.info(
                                f"Using similar lens for {raw_path.name}: {lenses[0]} "
                                f"(original: {lens_model})"
                            )
                            metadata["warnings"].append(
                                f"Exact lens '{lens_model}' not found, using similar lens: {lenses[0]}"
                            )
            except Exception as e:
                logger.debug(f"Could not find similar lens: {e}")
        
        if not lenses:
            metadata["warnings"].append(
                f"Lens not found in database: {lens_make or 'Unknown'} {lens_model} "
                f"(focal: {focal_length}mm). Cannot apply lens correction."
            )
            logger.warning(
                f"Lens not found in database for {raw_path.name}: "
                f"{lens_make or 'Unknown'} {lens_model} (focal: {focal_length}mm)"
            )
            return image, metadata
        
        lens = lenses[0]
        metadata["lens_info"]["found_in_db"] = True
        logger.debug(f"Found lens in database: {lens_make} {lens_model}")
        
        # Create modifier for this image
        # Note: lensfunpy.Modifier takes (lens, crop_factor, width, height)
        height, width = image.shape[:2]
        crop_factor = camera.crop_factor if hasattr(camera, 'crop_factor') else 1.0
        modifier = lensfunpy.Modifier(lens, crop_factor, width, height)
        
        # Set focal length and aperture
        modifier.initialize(focal_length, aperture if aperture else 2.8)
        
        # Apply corrections: distortion, chromatic aberration (TCA), and vignetting
        # Keep image as float32 for lensfun
        corrected_image = np.clip(image, 0.0, 1.0).astype(np.float32)
        
        # 1. Apply lens distortion correction
        # apply_geometry_distortion() returns a coordinate map for remapping
        distortion_applied = False
        try:
            coord_map = modifier.apply_geometry_distortion()
            if coord_map is not None:
                import cv2
                # coord_map is (height, width, 2) with (x, y) coordinates
                map_x = coord_map[:, :, 0].astype(np.float32)
                map_y = coord_map[:, :, 1].astype(np.float32)
                
                # Check for invalid coordinates and clamp them
                if np.any(~np.isfinite(map_x)) or np.any(~np.isfinite(map_y)):
                    logger.warning(
                        f"Found invalid coordinates in distortion map for {raw_path.name}. "
                        "Clamping to valid range."
                    )
                    map_x = np.nan_to_num(map_x, nan=0.0, posinf=width-1, neginf=0.0)
                    map_y = np.nan_to_num(map_y, nan=0.0, posinf=height-1, neginf=0.0)
                    map_x = np.clip(map_x, 0, width - 1)
                    map_y = np.clip(map_y, 0, height - 1)
                
                # Remap the image to correct distortion
                corrected_image = cv2.remap(
                    corrected_image,
                    map_x,
                    map_y,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE
                )
                # Clamp after remapping (interpolation can produce values slightly outside [0, 1])
                corrected_image = np.clip(corrected_image, 0.0, 1.0)
                distortion_applied = True
                metadata["corrections"] = metadata.get("corrections", [])
                metadata["corrections"].append("distortion")
                logger.info(f"✓ Applied distortion correction to {raw_path.name}")
            else:
                logger.debug(f"No distortion data available for {raw_path.name}")
        except Exception as e:
            logger.debug(f"Could not apply distortion correction: {e}")
        
        # 2. Apply chromatic aberration (TCA) and vignetting correction
        # apply_color_modification handles both TCA and vignetting in one call
        # Note: Some lens profiles produce invalid values, so we validate the result
        try:
            if corrected_image.dtype != np.float32:
                corrected_image = corrected_image.astype(np.float32)
            
            # Store image before color modification for fallback
            image_before_color = corrected_image.copy()
            
            result = modifier.apply_color_modification(corrected_image)
            if result:
                # Check how many invalid values were produced
                invalid_mask = ~np.isfinite(corrected_image) | (np.abs(corrected_image) > 10.0)
                num_invalid = np.sum(invalid_mask)
                total_pixels = corrected_image.size
                invalid_percent = 100.0 * num_invalid / total_pixels
                
                # If more than 5% of pixels are invalid, skip TCA/vignetting correction
                # This indicates the lens profile's correction data is problematic
                if invalid_percent > 5.0:
                    logger.warning(
                        f"TCA/vignetting correction produced {num_invalid} invalid values ({invalid_percent:.1f}%) "
                        f"for {raw_path.name}. Skipping TCA/vignetting correction."
                    )
                    # Revert to image before color modification (still has distortion correction)
                    # Ensure it's properly clamped to [0, 1] range
                    corrected_image = np.clip(image_before_color, 0.0, 1.0)
                    metadata["warnings"].append(
                        f"Skipped TCA/vignetting correction due to {invalid_percent:.1f}% invalid values"
                    )
                else:
                    # Some invalid values, but acceptable - replace them
                    if num_invalid > 0:
                        logger.warning(
                            f"Found {num_invalid} invalid values ({invalid_percent:.2f}%) "
                            f"after TCA/vignetting correction for {raw_path.name}. Replacing with pre-correction values."
                        )
                        corrected_image[invalid_mask] = image_before_color[invalid_mask]
                        metadata["warnings"].append(
                            f"Replaced {num_invalid} invalid values ({invalid_percent:.2f}%) after TCA/vignetting correction"
                        )
                    
                    # Record that TCA and vignetting were applied
                    metadata["corrections"] = metadata.get("corrections", [])
                    if "tca" not in metadata["corrections"]:
                        metadata["corrections"].append("tca")
                    if "vignetting" not in metadata["corrections"]:
                        metadata["corrections"].append("vignetting")
                    logger.info(f"✓ Applied TCA and vignetting correction to {raw_path.name}")
            else:
                logger.debug(f"No TCA/vignetting correction data available for {raw_path.name}")
        except Exception as e:
            logger.debug(f"Could not apply TCA/vignetting correction: {e}")
        
        # Ensure values are in valid range [0, 1]
        corrected_image = np.clip(corrected_image, 0.0, 1.0)
        
        if metadata.get("corrections"):
            metadata["correction_applied"] = True
            logger.info(
                f"Applied lens corrections to {raw_path.name}: {', '.join(metadata['corrections'])}"
            )
        else:
            metadata["warnings"].append("No corrections available for this lens/camera combination")
            return image, metadata
        
        return corrected_image, metadata
        
    except Exception as e:
        error_msg = f"Lens correction error: {e}"
        logger.warning(f"{error_msg} - returning original image")
        metadata["errors"].append(error_msg)
        metadata["warnings"].append("Lens correction failed, using original image")
        return image, metadata


def verify_lens_correction_setup() -> Dict[str, Any]:
    """
    Verify that lens correction is properly set up and available.
    
    Returns:
        Dictionary with verification results
    """
    result = {
        "lensfun_available": LENSFUN_AVAILABLE,
        "database_accessible": False,
        "sample_cameras": [],
        "warnings": [],
        "errors": []
    }
    
    if not LENSFUN_AVAILABLE:
        result["warnings"].append("lensfunpy not installed or not available on this platform")
        return result
    
    try:
        db = lensfunpy.Database()
        result["database_accessible"] = True
        
        # Try to find some sample cameras to verify database is working
        # Common camera makes to test
        test_makes = ["Canon", "Nikon", "Sony", "Fujifilm", "Olympus"]
        for make in test_makes:
            try:
                cameras = db.find_cameras(make, "")
                if cameras:
                    result["sample_cameras"].append(f"{make}: {len(cameras)} cameras found")
                    if len(result["sample_cameras"]) >= 3:
                        break
            except:
                pass
        
        if not result["sample_cameras"]:
            result["warnings"].append("Database accessible but no sample cameras found")
        
    except Exception as e:
        result["errors"].append(f"Error accessing lensfun database: {e}")
        result["database_accessible"] = False
    
    return result

