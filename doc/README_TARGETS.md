# Stage 3: Target Preprocessing

## Overview

Stage 3 converts final human-edited JPEGs into linear ML targets. This stage is fully isolated from Stage 1 (INGEST) and Stage 2 (RAW PREPROCESS).

## Purpose

- Load final edited JPEG images
- Remove encoding gamma (NOT artistic edits - preserves all artistic adjustments)
- Convert to linear RGB (representation change only, preserves artistic values)
- **NO normalization applied** - preserves exact artistic values in fixed display-referred scale
- Optionally downscale for training efficiency
- Output deterministic 16-bit linear PNGs suitable as ML targets

**Critical:** Per-image percentile normalization is **NOT** applied to targets. Normalization alters absolute brightness and is unsuitable for final artistic ground truth. Targets are preserved in a fixed display-referred scale to maintain artistic intent. The goal is to ensure targets represent the exact desired output appearance, not a renormalized version.

## Usage

### Basic Usage

```bash
python -m targets.cli \
    --input ingestion_index.json \
    --out target-data/ \
    --config config.yaml \
    --workers 1 \
    --verbose
```

### Arguments

- `--input`: Path to ingestion index JSON file (from Stage 1)
- `--out`: Root directory for target output
- `--config`: Path to YAML configuration file
- `--workers`: Number of worker processes (0 = sequential, default: 1)
- `--verbose`: Enable verbose logging (DEBUG level)

## Output Structure

```
<output_root>/
├── manifest.json              # Global manifest
├── targets.log                # Detailed log file
└── <group_id>/
    ├── target.png             # 16-bit linear RGB PNG
    └── manifest.json          # Per-group manifest
```

One target image per group (final edited JPEG).

## Configuration

Add to `config.yaml`:

```yaml
targets:
  enabled: true
  output_dir: "targets"
  workers: 1
  colorspace: "linear_srgb"
  # Normalization is NOT applied to targets - they preserve exact artistic values
  # Per-image percentile normalization alters absolute brightness and is unsuitable
  # for final artistic ground truth. Targets are preserved in fixed display-referred scale.
  downscale:
    enabled: false
    max_dim: 2048
    resample: "lanczos"
```

### Configuration Options

- `enabled`: Enable/disable target preprocessing
- `output_dir`: Output directory name
- `workers`: Number of parallel workers (1 = sequential)
- `colorspace`: Target colorspace (currently only "linear_srgb")
- **Normalization is NOT available for targets** - they preserve exact artistic values
- `downscale.enabled`: Enable downscaling (default: false)
- `downscale.max_dim`: Maximum dimension for longest side (default: 2048)
- `downscale.resample`: Resampling method ("lanczos" or "area", default: "lanczos")

## Processing Pipeline

For each final edited JPEG:

1. **Load JPEG** (`jpeg_loader.py`)
   - Extract ICC profile if present
   - Convert to RGB using ICC profile
   - If no ICC profile, assume sRGB

2. **Linearize** (`linearize.py`)
   - Invert encoding gamma (sRGB EOTF)
   - Convert to linear RGB
   - Does NOT undo artistic edits, tone curves, or contrast
   - Only changes representation (display-referred → scene-referred), preserves artistic values

3. **Clamp to [0, 1]** (no normalization)
   - **NO percentile normalization applied to targets**
   - Only clamps to [0, 1] to ensure valid numeric range
   - Preserves exact artistic values in fixed display-referred scale
   - Per-image percentile normalization alters absolute brightness and is unsuitable
     for final artistic ground truth. Targets represent the exact desired output appearance.

4. **Optional Resize** (`resize.py`)
   - Downscale if enabled
   - Maintains aspect ratio
   - High-quality resampling (Lanczos or area)

5. **Write PNG** (`writer.py`)
   - Convert to uint16
   - Write 16-bit linear RGB PNG
   - Generate manifest files

## Manifest Files

### Per-Group Manifest

Each group directory contains a `manifest.json` with:
- `group_id`: Group identifier
- `source_jpeg_path`: Path to source JPEG
- `output_png_path`: Path to output PNG
- `success`: Processing success status
- `metadata`: Detailed processing metadata including:
  - `icc_profile_used`: ICC profile handling method
  - `icc_profile_name`: ICC profile name (if available)
  - `normalization_enabled`: Always false for targets (normalization not applied)
  - `normalization_scale`: Always 1.0 (no scaling applied)
  - `downscale_applied`: Whether downscaling was applied
  - `original_resolution`: Original image dimensions
  - `output_resolution`: Output image dimensions
- `warnings`: List of warnings
- `errors`: List of errors

### Global Manifest

Root directory contains `manifest.json` with:
- `total_groups`: Total number of groups
- `processed`: Number of successfully processed targets
- `failed`: Number of failed targets
- `warnings`: Aggregated warnings
- `errors`: Aggregated errors
- `groups`: List of all group results

## Logging

- **Console**: Shows only warnings, errors, and important progress messages
- **Log File** (`targets.log`): Contains all detailed logs (DEBUG if `--verbose`, INFO otherwise)

## Error Handling

The pipeline is robust and will:
- Continue processing if a JPEG fails to load
- Record errors in manifest files
- Handle missing ICC profiles gracefully
- Handle malformed JPEGs without crashing

## Dependencies

- `pillow`: JPEG loading and ICC profile handling
- `numpy`: Image array manipulation
- `opencv-python`: PNG writing
- `pyyaml`: Configuration file parsing

## Notes

- This stage processes **targets**, not inputs
- The output is suitable for use as ML training targets
- Normalization is for ML stability, not photometric accuracy
- Encoding gamma is removed, but artistic edits are preserved
- Processing is deterministic (same input → same output)

