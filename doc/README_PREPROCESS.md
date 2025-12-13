# Preprocessing Module

## Overview

The preprocessing module (STAGE 2) converts RAW files referenced in ingest JSON into high-quality, deterministic, ML-ready 16-bit linear PNGs. It applies lens correction, exposure normalization, and ensures consistent output format.

## What It Does

1. **Reads ingest JSON** - Loads metadata from the ingest stage (STAGE 1)
2. **Decodes RAW files** - Uses rawpy to decode RAW files to linear RGB
3. **Applies white balance** - Uses camera/as-shot white balance
4. **Lens correction** - Applies distortion, chromatic aberration, and vignetting correction via lensfun (when available)
5. **Exposure normalization** - Normalizes exposure per (group_id, set_name) using robust percentile scaling
6. **Outputs 16-bit PNGs** - Writes full-resolution 16-bit linear RGB PNG files

## Output Structure

```
<output_root>/
└── <group_id>/
    ├── ambient/
    │   ├── frame_000.png
    │   ├── frame_001.png
    │   └── ...
    ├── flash/
    │   ├── frame_000.png
    │   └── ...
    ├── lights-on/
    │   └── ...
    └── manifest.json   # per-group manifest

<output_root>/manifest.json  # global manifest
```

## Usage

### Basic Usage

```bash
python -m preprocess.cli \
    --input ingestion_metadata.json \
    --out preprocessed-data/ \
    --config config.yaml
```

### With Custom Workers

```bash
python -m preprocess.cli \
    --input ingestion_metadata.json \
    --out preprocessed-data/ \
    --config config.yaml \
    --workers 4
```

### Verbose Logging

```bash
python -m preprocess.cli \
    --input ingestion_metadata.json \
    --out preprocessed-data/ \
    --config config.yaml \
    --verbose
```

## Configuration

Edit `config.yaml` to configure preprocessing:

```yaml
preprocess:
  enabled: true
  output_dir: "preprocessed-data"
  workers: 1                    # 1 = sequential (memory-efficient), >1 = parallel (uses more memory)
  colorspace: "linear_srgb"
  wb:
    mode: "camera"               # "camera" or "daylight"
  lensfun:
    enabled: true
  exposure_norm:
    enabled: true
    percentile: 99               # Percentile for robust scaling
    target: 0.95                 # Target value for percentile
    scope: "per_group_per_set"   # Normalization scope
```

## Memory Management

The preprocessing module is designed to be memory-efficient and avoid Out-Of-Memory (OOM) errors:

### Memory-Efficient Processing

- **Two-pass normalization**: Computes normalization scale using sampled pixels, then processes images one at a time
- **Immediate writing**: Images are written to disk immediately after processing, freeing memory
- **Explicit garbage collection**: Memory is freed after each image
- **Sequential processing by default**: Defaults to `workers: 1` to avoid memory issues

### If You Encounter OOM Errors

1. **Use sequential processing**: Set `workers: 1` in config or use `--workers 1`
2. **Disable parallel processing**: Don't use `--workers 0` or high worker counts
3. **Process smaller batches**: Split your ingest JSON into smaller files
4. **Check available RAM**: Ensure you have sufficient RAM for at least 2-3 full-resolution images

### Parallel Processing

Parallel processing (`workers > 1`) can speed up processing but uses significantly more memory:
- Each worker process loads images into memory
- Memory usage = `workers × image_size × 2` (for two-pass normalization)
- Only use parallel processing if you have sufficient RAM

## Processing Pipeline

For each RAW file:

1. **Decode** - Decode RAW using rawpy with:
   - Linear output (gamma = (1,1))
   - No auto-brightness (no_auto_bright = True)
   - Camera white balance
   - Linear sRGB color space (matrix only, no gamma curve)

2. **Lens Correction** (if enabled):
   - Distortion correction
   - Chromatic aberration correction
   - Vignetting correction
   - Gracefully skips if lens profile unavailable

3. **Exposure Normalization** (per set):
   - Compute robust percentile (default: 99th percentile)
   - Scale so percentile → target value (default: 0.95)
   - Apply same scale to all images in the set

4. **Output**:
   - Clamp to [0, 1]
   - Convert to uint16 (0-65535)
   - Write 16-bit RGB PNG

## Requirements

Install dependencies:

```bash
pip install rawpy numpy pillow imageio pyyaml
```

For lens correction (Linux/macOS only):

```bash
pip install lensfunpy
```

Note: `lensfunpy` is not available on Windows. The preprocessing will continue without lens correction if unavailable.

## Lensfun Troubleshooting

### Missing Lens Profiles

If lens correction is enabled but profiles are missing:

- The preprocessing will log a warning and continue
- The original image will be used (no correction applied)
- This is recorded in the manifest

### Installing Lensfun Database

On Linux:

```bash
# Ubuntu/Debian
sudo apt-get install lensfun-data

# Fedora
sudo dnf install lensfun-data
```

On macOS:

```bash
brew install lensfun
```

The lensfun database is typically installed system-wide and automatically detected by `lensfunpy`.

### Extracting Camera/Lens Metadata

For lens correction to work, the preprocessing needs:
- Camera make/model (from EXIF)
- Lens make/model (from EXIF)
- Focal length (from EXIF)
- Aperture (from EXIF)

If this metadata is missing from EXIF, lens correction will be skipped with a warning.

## Cross-Platform Notes

### Windows

- `lensfunpy` is not available on Windows
- Lens correction will be automatically disabled
- All other processing works normally

### Linux/macOS

- Full functionality including lens correction
- Ensure lensfun database is installed system-wide

## Determinism

The preprocessing is designed to be deterministic:

- Groups, sets, and files are sorted before processing
- Processing the same input twice produces identical outputs
- No random operations or non-deterministic algorithms

## Error Handling

The preprocessing is robust and never crashes due to:

- Missing EXIF data
- Missing lensfun database
- Missing lens profiles
- Individual RAW decode failures

All errors and warnings are recorded in the manifest files.

## Manifest Files

### Per-Group Manifest

Each group directory contains `manifest.json` with:

```json
{
  "group_id": "DSC02488",
  "generated_at": "2024-01-01T12:00:00",
  "sets": {
    "ambient": {
      "num_images": 5,
      "num_failed": 0,
      "images": [...],
      "warnings": [],
      "errors": []
    },
    ...
  }
}
```

### Global Manifest

Root output directory contains `manifest.json` with:

```json
{
  "generated_at": "2024-01-01T12:00:00",
  "num_groups": 10,
  "num_processed": 50,
  "num_failed": 0,
  "groups": [...],
  "warnings": [],
  "errors": []
}
```

## Troubleshooting

### No Images Processed

- Check that input JSON path is correct
- Verify JSON file is valid and contains groups
- Check file permissions for RAW files

### All Images Failed

- Verify rawpy can decode your RAW format
- Check that RAW files are not corrupted
- Review error messages in manifest files

### Lens Correction Not Working

- Verify lensfun database is installed (Linux/macOS)
- Check that EXIF contains camera/lens metadata
- Review warnings in manifest files

### Memory Issues

- Reduce number of workers (`--workers 1`)
- Process smaller batches of groups
- Ensure sufficient RAM for image processing

