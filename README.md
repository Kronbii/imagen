# Image Processing Pipeline

A complete pipeline for processing real estate photography sessions, converting RAW images and final JPEGs into a structured dataset ready for machine learning.

## Quick Start

The pipeline consists of 4 sequential stages. Run them in order:

```bash
# Stage 1: Ingestion - Organize RAW files and final JPEGs
python ingest.py --config config.yaml

# Stage 2: RAW Preprocessing - Convert and correct RAW images
python -m preprocess.cli \
    --input ingestion_metadata.json \
    --out preprocessed-data \
    --config config.yaml

# Stage 3: Target Preprocessing - Process final JPEG targets
python -m targets.cli \
    --input ingestion_index.json \
    --out target-data \
    --config config.yaml

# Stage 4: Data Loading - Create PyTorch Dataset (for training)
# This is done programmatically - see dataloader module
```

## Pipeline Overview

### Stage 1: Ingestion (`ingest.py`)
**What it does:**
- Scans your listing folder for RAW files (.ARW, .CR2, .CR3, .NEF, .DNG) and final JPEGs
- Groups RAW files with their corresponding final JPEG based on timestamps
- Detects ambient exposure brackets (5 images: -6, -3, 0, +3, +6 EV)
- Classifies images into ambient, flash, and lights-on stacks
- Creates an ingestion index JSON file

**Input:** Listing folder with RAW files and final JPEGs  
**Output:** `ingestion_index.json`, `ingestion_metadata.json`, `ingestion_debug.txt`

**Example:**
```bash
python ingest.py --config config.yaml --verbose
```

**For more details:** See [doc/README_INGEST.md](doc/README_INGEST.md)

---

### Stage 2: RAW Preprocessing (`preprocess/`)
**What it does:**
- Decodes RAW files to linear RGB
- Applies lens correction (distortion, chromatic aberration, vignetting)
- Normalizes exposure across images (for ML stability - optional)
- Saves as 16-bit PNG files

**Note:** Normalization is available for inputs (Stage 2) but NOT for targets (Stage 3). Targets preserve exact artistic values.

**Input:** Ingestion index JSON + RAW files  
**Output:** `preprocessed-data/` directory with organized PNG files

**Example:**
```bash
python -m preprocess.cli \
    --input ingestion_metadata.json \
    --out preprocessed-data \
    --config config.yaml \
    --verbose
```

**For more details:** See [doc/README_PREPROCESS.md](doc/README_PREPROCESS.md)

---

### Stage 3: Target Preprocessing (`targets/`)
**What it does:**
- Loads final JPEG images
- Converts to linear RGB color space (removes encoding gamma, preserves artistic edits)
- **No normalization applied** - preserves exact artistic values in fixed display-referred scale
- Saves as 16-bit PNG files

**Important:** Targets are NOT normalized. Per-image percentile normalization alters absolute brightness and is unsuitable for final artistic ground truth. Targets represent the exact desired output appearance.

**Input:** Ingestion index JSON + final JPEG files  
**Output:** `target-data/` directory with target PNG files

**Example:**
```bash
python -m targets.cli \
    --input ingestion_index.json \
    --out target-data \
    --config config.yaml \
    --verbose
```

**For more details:** See [doc/README_TARGETS.md](doc/README_TARGETS.md)

---

### Stage 4: Data Loading (`dataloader/`)
**What it does:**
- Creates a PyTorch Dataset from preprocessed data
- Loads images as tensors (float32, range [0, 1])
- Handles variable-length sets (ambient, flash, lights-on)
- Provides DataLoader for training

**Input:** Ingestion index JSON + preprocessed data + target data  
**Output:** PyTorch Dataset and DataLoader

**Example:**
```python
from dataloader import MultiSetDataset, create_dataloader

dataset = MultiSetDataset(
    ingest_index_path="ingestion_index.json",
    inputs_root="preprocessed-data",
    targets_root="target-data"
)

dataloader = create_dataloader(
    dataset=dataset,
    batch_size=1,
    shuffle=True,
    num_workers=0
)
```

**For more details:** See [doc/README_DATALOADER.md](doc/README_DATALOADER.md)

---

## Understanding TCA/Vignetting Warnings

During Stage 2 (RAW preprocessing), you may see warnings like:

```
WARNING - Found 1234 invalid values (0.15%) after TCA/vignetting correction for DSC02488.ARW
WARNING - Replaced 1234 invalid values (0.15%) after TCA/vignetting correction
```

**These warnings are normal and expected.** Here's why:

### What is TCA/Vignetting Correction?
- **TCA (Transverse Chromatic Aberration)**: Color fringing at image edges
- **Vignetting**: Darkening at image corners

The pipeline uses lens correction profiles (via lensfun) to fix these optical imperfections.

### Why Invalid Values Occur
Lens correction uses mathematical transformations that can produce:
- Values slightly outside the valid range (e.g., -0.001 or 1.001)
- NaN or infinity values at extreme edges

### What the Pipeline Does
1. **Applies correction** using the lens profile
2. **Detects invalid values** (NaN, infinity, or out-of-range)
3. **Replaces invalid pixels** with pre-correction values
4. **Warns you** if more than 0.1% of pixels were replaced

### When to Worry
- **< 1% invalid values**: Normal, safe to ignore
- **1-5% invalid values**: Acceptable, minor edge artifacts
- **> 5% invalid values**: The pipeline automatically skips TCA/vignetting correction and only applies distortion correction

**Bottom line:** These warnings indicate the pipeline is working correctly and handling edge cases properly. You can safely ignore them unless the percentage is very high (>5%).

---

## Input Structure

Your input data should be organized like this:

```
data/
└── ListingName/              # e.g., "Columbus"
    ├── DSC02488.JPG         # Final JPEG (target image)
    ├── DSC02488.ARW         # RAW files for this group
    ├── DSC02489.ARW
    ├── DSC02490.ARW
    ├── ...
    ├── DSC02516.JPG         # Another final JPEG
    ├── DSC02517.ARW         # RAW files for this group
    └── ...
```

### Requirements:
- **RAW files**: `.ARW`, `.CR2`, `.CR3`, `.NEF`, or `.DNG`
- **Final JPEGs**: `.JPG` or `.JPEG`
- **Naming**: RAW files should have timestamps close to their corresponding final JPEG
- **Ambient brackets**: Should be 5 consecutive RAW files with EV values: -6, -3, 0, +3, +6

### Configuration:
Edit `config.yaml` to point to your data:

```yaml
root_dir: "/path/to/your/data"
listing_folder_name: "ListingName"
```

---

## Output Structure

After running all stages, you'll have:

```
project-root/
├── ingestion_index.json          # Stage 1 output
├── ingestion_metadata.json       # Stage 1 detailed metadata
├── ingestion_debug.txt           # Stage 1 human-readable log
│
├── preprocessed-data/            # Stage 2 output
│   ├── DSC02488/
│   │   ├── ambient/
│   │   │   ├── frame_001.png
│   │   │   ├── frame_002.png
│   │   │   └── ...
│   │   ├── flash/
│   │   │   ├── frame_001.png
│   │   │   └── ...
│   │   └── lights-on/            # May be empty for "lights off" groups
│   │       └── ...
│   ├── DSC02516/
│   │   └── ...
│   └── manifest.json
│
└── target-data/                  # Stage 3 output
    ├── DSC02488/
    │   ├── target.png
    │   └── manifest.json
    ├── DSC02516/
    │   └── ...
    └── manifest.json
```

### File Formats:
- **All images**: 16-bit PNG, linear RGB, float32 range [0, 1]
- **Dimensions**: May vary slightly due to lens correction (pipeline handles this automatically)
- **Channels**: RGB (3 channels)

---

## Validation

After running the pipeline, validate everything:

```bash
python validate_pipeline.py \
    --ingest-index ingestion_index.json \
    --inputs preprocessed-data \
    --targets target-data \
    --samples 3
```

This checks:
- ✅ All required files exist
- ✅ Image dimensions are consistent
- ✅ DataLoader can load samples
- ✅ Tensor shapes are correct

---

## Configuration

Edit `config.yaml` to customize:

```yaml
# Data paths
root_dir: "/path/to/data"
listing_folder_name: "Columbus"

# Preprocessing options
preprocess:
  enabled: true
  output_dir: "preprocessed-data"
  workers: 1                    # 1 = sequential (memory-efficient)
  lensfun:
    enabled: true              # Lens correction
  exposure_norm:
    enabled: true
    percentile: 99
    target: 0.95

# Target preprocessing
# NOTE: Normalization is NOT applied to targets - they preserve exact artistic values
targets:
  enabled: true
  output_dir: "target-data"
  workers: 1
  # Normalization disabled - targets preserve exact artistic values in fixed display-referred scale
```

---

## Troubleshooting

### "No module named 'torch'"
Install PyTorch:
```bash
pip install torch torchvision
```

### "lensfunpy not available"
Lens correction requires `lensfunpy`. On Linux/Mac:
```bash
pip install lensfunpy
```
On Windows, lens correction will be skipped (warnings are normal).

### Out of Memory (OOM) errors
- Use `workers: 1` in config (sequential processing)
- Process fewer samples at a time
- Ensure you have enough RAM (large images require ~5-10GB per sample)

### Missing lights-on stacks
This is **normal** for "lights off" groups. The pipeline handles this by returning empty tensors.

---

## Feature Documentation

For detailed information about each stage:

- **[Stage 1: Ingestion](doc/README_INGEST.md)** - File scanning, grouping, bracket detection
- **[Stage 2: Preprocessing](doc/README_PREPROCESS.md)** - RAW decoding, lens correction, normalization
- **[Stage 3: Targets](doc/README_TARGETS.md)** - JPEG processing, linearization
- **[Stage 4: DataLoader](doc/README_DATALOADER.md)** - PyTorch Dataset creation

---

## Requirements

See `requirements.txt` for full dependencies. Key packages:

- `rawpy` - RAW file decoding
- `lensfunpy` - Lens correction (Linux/Mac)
- `torch` - PyTorch for data loading
- `Pillow` - Image I/O
- `numpy` - Array operations

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## Support

For issues or questions:
1. Check the feature documentation in `doc/`
2. Review log files: `preprocessed-data/preprocess.log`, `target-data/targets.log`
3. Run validation: `python validate_pipeline.py`

