# Labeling Preprocessed Images

This guide explains how to label your preprocessed images for the training pipeline.

## Overview

The `label_preprocessed_images.py` script automatically labels images in each listing directory according to:

1. **Ambient Images**: First 5 PNG files (sorted by filename number) → `ev-6`, `ev-3`, `ev+0`, `ev+3`, `ev+6`
2. **Flash Images**: Remaining PNG files → `flash_01`, `flash_02`, `flash_03`, etc.
3. **Final Image**: JPG file → `target.png` (or kept as original name)

## Labeling Rules

### Ambient Images (5 images)
- Sorted by number in filename (lowest number = darkest = ev-6)
- Labeled as: `ev-6`, `ev-3`, `ev+0`, `ev+3`, `ev+6`
- Example: If `DSC05497.png` is the lowest number, it becomes `DSC05497_ev-6.png`

### Flash Images (variable count)
- All PNG files after the first 5 ambient images
- Labeled sequentially: `flash_01`, `flash_02`, `flash_03`, etc.
- Example: If `DSC05501.png` is ev+6, then `DSC05502.png` becomes `DSC05502_flash_01.png`

### Final Image (JPG)
- Renamed to `target.png` (or kept as original with `--keep-jpg`)

## Usage

### Basic Usage (Dry Run)

```bash
# See what would happen (recommended first step)
python label_preprocessed_images.py preprocessed_data/
```

### Actually Label Files

```bash
# Rename files
python label_preprocessed_images.py preprocessed_data/ --no-dry-run
```

### Process Specific Listing

```bash
# Process only one listing
python label_preprocessed_images.py preprocessed_data/ --listing 02488 --no-dry-run
```

### Keep JPG Original Name

```bash
# Keep JPG files with original names (don't rename to target.png)
python label_preprocessed_images.py preprocessed_data/ --keep-jpg --no-dry-run
```

### Use Different Target Name

```bash
# Use 'final.png' instead of 'target.png'
python label_preprocessed_images.py preprocessed_data/ --target final.png --no-dry-run
```

## Example

### Before Labeling

```
02488/
  DSC05497.png
  DSC05498.png
  DSC05499.png
  DSC05500.png
  DSC05501.png
  DSC05502.png
  DSC05503.png
  DSC05504.jpg
```

### After Labeling

```
02488/
  DSC05497_ev-6.png
  DSC05498_ev-3.png
  DSC05499_ev+0.png
  DSC05500_ev+3.png
  DSC05501_ev+6.png
  DSC05502_flash_01.png
  DSC05503_flash_02.png
  target.png
```

## How It Works

1. **Extracts numbers** from filenames (e.g., `DSC05497` → `5497`)
2. **Sorts all PNG files** by number
3. **First 5 PNGs** → Ambient images (ev-6, ev-3, ev+0, ev+3, ev+6)
4. **Remaining PNGs** → Flash images (flash_01, flash_02, ...)
5. **JPG files** → Renamed to `target.png`

## Notes

- The script assumes exactly 5 ambient images
- If you have more or fewer than 5, it will warn you
- Flash images are labeled sequentially starting from 1
- Already labeled files (with `ev-` or `flash_` in name) are handled correctly
- The script works recursively through all listing directories

## Integration with Training

After labeling, your directory structure will match what the training pipeline expects:

```
preprocessed_data/
  Columbus/
    02488/
      DSC05497_ev-6.png
      DSC05498_ev-3.png
      DSC05499_ev+0.png
      DSC05500_ev+3.png
      DSC05501_ev+6.png
      DSC05502_flash_01.png
      DSC05503_flash_02.png
      target.png
```

The dataset loader will automatically:
- Sort ambient images by EV value
- Load flash images in order
- Use `target.png` as the target image

