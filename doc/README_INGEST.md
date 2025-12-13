# Dataset Ingestion Module

## Notes
<!-- Add your custom notes for the client here -->


---

## Overview

The dataset ingestion module processes photography sessions and organizes RAW images and final JPGs into a structured dataset index. It automatically groups RAWs with their corresponding final images based on timestamps, detects ambient exposure brackets, and classifies flash images.

## What It Does

1. **Scans** a listing folder for RAW files (.ARW, .CR2, .CR3, .NEF, .DNG) and final JPGs
2. **Reads EXIF metadata** from all images to extract timestamps and camera settings
3. **Groups RAWs to finals** using time-based windows (assigns each RAW to its nearest final JPG)
4. **Detects ambient brackets** (5 consecutive RAWs with exposure values: -6, -3, 0, +3, +6 EV)
5. **Classifies images** into:
   - **Ambient stack**: The detected ambient exposure bracket
   - **Flash stack**: All other RAWs assigned to that final
   - **Ignored**: RAWs that couldn't be assigned to any final

## Output Files

The script generates three output files:

1. **`ingestion_index.json`** - Simplified index (one entry per final image)
   - Lists filenames only (no paths)
   - Shows which RAWs belong to each final
   - Primary file for dataset processing

2. **`ingestion_metadata.json`** - Detailed metadata
   - Full paths and EXIF data for all images
   - Camera settings (ISO, shutter, aperture, EV)
   - Debug information

3. **`ingestion_debug.txt`** - Human-readable log
   - Summary statistics
   - Per-final breakdown
   - List of ignored files with reasons

## Usage

### Basic Usage

```bash
python ingest.py --config config.yaml
```

### Dry Run (Preview Without Writing Files)

```bash
python ingest.py --config config.yaml --dry-run
```

### Verbose Logging

```bash
python ingest.py --config config.yaml --verbose
```

## Configuration

Edit `config.yaml` to set:

- **`root_dir`**: Base directory containing listing folders
- **`listing_folder_name`**: Name of the listing folder to process (e.g., "Columbus")
- **`index_path`**: Output path for simplified index JSON
- **`metadata_path`**: Output path for detailed metadata JSON
- **`debug_path`**: Output path for debug log file

## Requirements

Install dependencies:

```bash
pip install exifread pyyaml
```

## Example Output

The index JSON structure:

```json
[
  {
    "final_jpg": "DSC02488.JPG",
    "ambient_stack": ["DSC02485.ARW", "DSC02486.ARW", "DSC02487.ARW", "DSC02488.ARW", "DSC02489.ARW"],
    "flash_stack": ["DSC02477.ARW", "DSC02478.ARW"],
    "lights_on_stack": [],
    "ignored_raws": [],
    "listing": "Columbus"
  }
]
```

## Troubleshooting

- **No ambient brackets detected**: Check that RAWs have consistent ISO and aperture, with EV values exactly matching [-6, -3, 0, 3, 6]
- **Files ignored**: Check EXIF data - files missing DateTimeOriginal cannot be processed
- **Wrong groupings**: Verify timestamps in EXIF data are correct

