"""
RAW file decoder module.

Decodes RAW files using rawpy and produces linear RGB output.
Falls back to tifffile+imagecodecs for DNG 1.7 files with JPEG XL compression
(e.g. Canon EOS R5 files converted by Adobe DNG Converter 16+), where rawpy's
bundled LibRaw cannot unpack the JXL pixel data.

JXL DNG colour pipeline (per DNG spec section 6.3):
  1. Decode JXL tiles via tifffile + imagecodecs
  2. Apply OpcodeList2 MapPolynomial per-channel (linearisation before colour matrix)
  3. White balance: diag(1/AsShotNeutral) × inv(CameraCalibration2)
  4. ForwardMatrix2:  camera-native → XYZ D50
  5. Bradford:        XYZ D50 → XYZ D65
  6. XYZ D65 → linear sRGB  (IEC 61966-2-1)
"""

import struct
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import logging
import numpy as np
import rawpy

logger = logging.getLogger(__name__)


# ── JXL DNG helpers ──────────────────────────────────────────────────────────────

def _parse_rationals(raw, n: int) -> np.ndarray:
    """Parse n rational pairs (numerator, denominator) into float64 array."""
    return np.array([raw[i * 2] / raw[i * 2 + 1] for i in range(n)], dtype=np.float64)


def _decode_opcodelist2_polynomials(blob: bytes) -> dict:
    """
    Parse OpcodeList2 (TIFF tag 51009) and return any MapPolynomial (opcode 8)
    entries as {plane_index: [coefficients]}.

    These polynomials linearise the JXL-stored pixel data back to camera-native
    linear values and must be applied *before* the colour matrix.
    """
    polys: dict = {}
    if not blob:
        return polys
    try:
        pos = 0
        n_ops = struct.unpack_from('>I', blob, pos)[0]; pos += 4
        for _ in range(n_ops):
            op_id  = struct.unpack_from('>I', blob, pos)[0]; pos += 4
            _      = struct.unpack_from('>I', blob, pos)[0]; pos += 4  # version
            _      = struct.unpack_from('>I', blob, pos)[0]; pos += 4  # flags
            dlen   = struct.unpack_from('>I', blob, pos)[0]; pos += 4
            ds     = pos
            if op_id == 8:  # MapPolynomial
                vals   = struct.unpack_from('>9I', blob, ds)
                plane  = vals[4]
                degree = vals[8]
                coeffs = list(struct.unpack_from(f'>{degree + 1}d', blob, ds + 36))
                polys[plane] = coeffs
                logger.debug(f"OpcodeList2 MapPolynomial plane={plane} degree={degree} "
                             f"coeffs={[round(c, 6) for c in coeffs]}")
            pos = ds + dlen
    except Exception as e:
        logger.warning(f"Failed to parse OpcodeList2 polynomials: {e}")
    return polys


def _apply_polynomials(data: np.ndarray, polys: dict) -> np.ndarray:
    """Apply per-channel MapPolynomial curves to (H, W, 3) float32 data."""
    if not polys:
        return data
    out = data.copy()
    for plane, coeffs in polys.items():
        if plane >= data.shape[2]:
            continue
        ch = data[:, :, plane].astype(np.float64)
        result = np.zeros_like(ch)
        for i, c in enumerate(coeffs):
            result += c * (ch ** i)
        out[:, :, plane] = np.clip(result, 0.0, 1.0).astype(np.float32)
    return out


# ── JXL DNG fallback ─────────────────────────────────────────────────────────

def _decode_jxl_dng_via_tifffile(
    raw_path: Path,
    metadata: dict,
) -> Optional[np.ndarray]:
    """
    Decode a DNG 1.7 file whose main image is JPEG XL compressed.

    Adobe DNG Converter (v16+) stores Canon EOS R5 CR3 files as DNG 1.7 with
    JPEG XL compression (TIFF compression tag 52546).  LibRaw ≤0.22 cannot
    unpack the JXL pixel data, but imagecodecs can.

    The full DNG colour pipeline is applied (DNG spec section 6.3):
      1. Decode uint16 pixel data via tifffile + imagecodecs
      2. Apply OpcodeList2 MapPolynomial per-channel (linearisation)
      3. White balance: diag(1/AsShotNeutral) × inv(CameraCalibration2)
      4. ForwardMatrix2: camera-native → XYZ D50
      5. Bradford: XYZ D50 → XYZ D65
      6. XYZ D65 → linear sRGB (IEC 61966-2-1)

    Returns the (H, W, 3) float32 linear-sRGB array, or None on failure.
    """
    try:
        import tifffile  # lazy import – not needed for the common rawpy path
    except ImportError:
        logger.error("tifffile not installed – cannot decode JXL DNG. Run: pip install tifffile imagecodecs")
        return None

    try:
        with tifffile.TiffFile(str(raw_path)) as tif:
            # ── Find the largest 3-channel uint16 series (full-res image) ────
            best = None
            best_pixels = 0
            for s in tif.series:
                if len(s.shape) == 3 and s.shape[2] == 3 and np.dtype(s.dtype) == np.dtype(np.uint16):
                    pixels = s.shape[0] * s.shape[1]
                    if pixels > best_pixels:
                        best = s
                        best_pixels = pixels

            if best is None:
                logger.error(f"No full-res 3-channel uint16 series found in {raw_path}")
                return None

            rgb_u16 = best.levels[0].asarray()  # (H, W, 3) uint16 camera-native

            # ── Collect colour tags from main IFD AND full-res sub-IFD ───────
            # OpcodeList2 (tag 51009) lives in the full-res sub-IFD, not the
            # main IFD, so we must scan both to find it.
            tags = {t.code: t.value for t in tif.pages[0].tags.values()}
            for page in best.levels[0].pages:
                tags.update({t.code: t.value for t in page.tags.values()})
                break  # only need the first page for metadata

        # ── Normalise to [0, 1] ──────────────────────────────────────────────
        data = rgb_u16.astype(np.float32) / 65535.0

        # ── OpcodeList2 (51009): MapPolynomial per-channel linearisation ──────
        # These polynomials undo the tone-curve baked into the JXL pixel data
        # and must be applied *before* the colour matrix.
        opcode_blob = bytes(tags[51009]) if 51009 in tags else b''
        polys = _decode_opcodelist2_polynomials(opcode_blob)
        if polys:
            data = _apply_polynomials(data, polys)
            logger.debug(f"Applied OpcodeList2 polynomials for planes: {sorted(polys.keys())}")
        else:
            logger.debug("No OpcodeList2 MapPolynomial found – skipping linearisation step")

        # ── AsShotNeutral (50728): rational pairs [R, G, B] ──────────────────
        asn = _parse_rationals(tags[50728], 3)

        # ── CameraCalibration2 (50724): per-camera calibration correction ─────
        # WB = diag(1/AsShotNeutral) @ inv(CameraCalibration2)
        # This corrects for per-camera-body calibration deviations.
        if 50724 in tags:
            CC2 = _parse_rationals(tags[50724], 9).reshape(3, 3)
            WB = np.diag(1.0 / asn) @ np.linalg.inv(CC2)
        else:
            WB = np.diag(1.0 / asn)
        wb_str = [round(v, 4) for v in (1.0 / asn).tolist()]
        metadata["white_balance"] = "as_shot"
        metadata["wb_multipliers"] = wb_str

        # ── ForwardMatrix2 (50965): camera native → XYZ D50 ─────────────────
        FM = _parse_rationals(tags[50965], 9).reshape(3, 3)

        # ── Bradford chromatic adaptation: XYZ D50 → XYZ D65 ────────────────
        bradford = np.array([
            [ 0.9555766, -0.0230393,  0.0631636],
            [-0.0282895,  1.0099416,  0.0210077],
            [ 0.0122982, -0.0204830,  1.3299098],
        ], dtype=np.float64)

        # ── XYZ D65 → linear sRGB (IEC 61966-2-1) ───────────────────────────
        xyz2srgb = np.array([
            [ 3.2404542, -1.5371385, -0.4985314],
            [-0.9692660,  1.8760108,  0.0415560],
            [ 0.0556434, -0.2040259,  1.0572252],
        ], dtype=np.float64)

        # ── Compose into a single 3×3 matrix ─────────────────────────────────
        # sRGB = xyz2srgb @ bradford @ FM @ WB @ camera_pixel
        M = xyz2srgb @ bradford @ FM @ WB

        # ── Apply colour pipeline ─────────────────────────────────────────────
        flat = data.reshape(-1, 3).astype(np.float64)
        rgb_linear = (flat @ M.T).reshape(data.shape).astype(np.float32)
        # Clip negatives (out-of-gamut shadows); allow values > 1 (highlights),
        # matching rawpy's scene-referred linear output convention.
        rgb_linear = np.clip(rgb_linear, 0, None)

        metadata["decoder"] = "tifffile_jxl_fallback"
        metadata["shape"] = list(rgb_linear.shape)
        metadata["dtype"] = str(rgb_linear.dtype)
        metadata["min_value"] = float(np.min(rgb_linear))
        metadata["max_value"] = float(np.max(rgb_linear))

        logger.debug(
            f"JXL fallback decoded {raw_path.name}: "
            f"shape={rgb_linear.shape}, "
            f"range=[{metadata['min_value']:.4f}, {metadata['max_value']:.4f}]"
        )
        return rgb_linear

    except Exception as e:
        logger.error(f"tifffile JXL fallback failed for {raw_path}: {e}")
        return None


# ── Main decoder ──────────────────────────────────────────────────────────────

def decode_raw_to_linear(
    raw_path: Path,
    use_camera_wb: bool = True
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    """
    Decode RAW file to linear RGB array.

    Processing steps (rawpy path):
    1. Decode RAW using rawpy
    2. Demosaic
    3. Output linear (no gamma, no auto-bright)
    4. Apply camera/as-shot white balance
    5. Convert to linear sRGB (matrix only, no gamma curve)

    For DNG 1.7 + JPEG XL files that rawpy cannot unpack, a tifffile/
    imagecodecs fallback is used automatically.

    Args:
        raw_path: Path to RAW file
        use_camera_wb: If True, use camera/as-shot WB; otherwise use daylight WB

    Returns:
        Tuple of (image_array, metadata_dict)
        - image_array: Linear RGB array in shape (H, W, 3), dtype float32, range [0, inf)
        - metadata_dict: Dictionary with processing metadata and warnings

    If decoding fails, returns (None, error_metadata_dict)
    """
    metadata = {
        "raw_path": str(raw_path),
        "warnings": [],
        "errors": []
    }

    # ── rawpy path ────────────────────────────────────────────────────────────
    _rawpy_unsupported = False
    try:
        with rawpy.imread(str(raw_path)) as raw:
            # Get camera white balance multipliers.
            # NOTE: accessing .camera_whitebalance / .daylight_whitebalance
            # triggers rawpy's internal unpack step.  For JXL DNGs that LibRaw
            # cannot unpack this raises LibRawFileUnsupportedError, which puts
            # the rawpy object into an error state so the subsequent fallback
            # call also raises LibRawOutOfOrderCallError.  We catch both and
            # route to the tifffile fallback below.
            wb = None
            if use_camera_wb:
                try:
                    wb = raw.camera_whitebalance
                    metadata["white_balance"] = "camera"
                    if hasattr(wb, 'tolist'):
                        metadata["wb_multipliers"] = wb.tolist()
                    elif isinstance(wb, (list, tuple)):
                        metadata["wb_multipliers"] = list(wb)
                    else:
                        metadata["wb_multipliers"] = [float(x) for x in wb]
                except (rawpy.LibRawFileUnsupportedError,
                        rawpy.LibRawOutOfOrderCallError):
                    # JXL DNG – hand off to tifffile fallback immediately.
                    _rawpy_unsupported = True
                except Exception as e:
                    logger.warning(f"Could not get camera WB for {raw_path}: {e}")
                    try:
                        wb = raw.daylight_whitebalance
                        metadata["white_balance"] = "daylight_fallback"
                        metadata["warnings"].append(f"Camera WB unavailable, using daylight: {e}")
                    except (rawpy.LibRawFileUnsupportedError,
                            rawpy.LibRawOutOfOrderCallError):
                        _rawpy_unsupported = True
            else:
                try:
                    wb = raw.daylight_whitebalance
                    metadata["white_balance"] = "daylight"
                except (rawpy.LibRawFileUnsupportedError,
                        rawpy.LibRawOutOfOrderCallError):
                    _rawpy_unsupported = True

            if _rawpy_unsupported:
                # Exit the `with` block cleanly; fallback runs after.
                raise rawpy.LibRawFileUnsupportedError(b"JXL not supported by this LibRaw build")

            rgb = raw.postprocess(
                gamma=(1, 1),           # Linear (no gamma)
                no_auto_bright=True,    # Disable auto brightness
                bright=1.0,
                output_color=rawpy.ColorSpace.sRGB,
                output_bps=16,
                use_camera_wb=False,    # WB applied via user_wb
                user_wb=wb,
                demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            )

            rgb_float = rgb.astype(np.float32) / 65535.0

            metadata["shape"] = list(rgb_float.shape)
            metadata["dtype"] = str(rgb_float.dtype)
            metadata["min_value"] = float(np.min(rgb_float))
            metadata["max_value"] = float(np.max(rgb_float))

            logger.debug(
                f"Decoded {raw_path.name}: shape={rgb_float.shape}, "
                f"range=[{metadata['min_value']:.4f}, {metadata['max_value']:.4f}]"
            )
            return rgb_float, metadata

    except (rawpy.LibRawFileUnsupportedError, rawpy.LibRawOutOfOrderCallError) as e:
        # ── tifffile / JXL fallback ───────────────────────────────────────────
        logger.debug(f"{raw_path.name}: rawpy cannot unpack ({e}), trying JXL tifffile fallback")
        metadata["warnings"].append(f"rawpy unsupported ({e}); decoded via tifffile JXL fallback")
        rgb_float = _decode_jxl_dng_via_tifffile(raw_path, metadata)
        if rgb_float is not None:
            return rgb_float, metadata
        error_msg = f"Failed to decode RAW file {raw_path}: {e} (tifffile fallback also failed)"
        metadata["errors"].append(error_msg)
        return None, metadata

    except Exception as e:
        error_msg = f"Failed to decode RAW file {raw_path}: {e}"
        logger.error(error_msg)
        metadata["errors"].append(error_msg)
        return None, metadata

