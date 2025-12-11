# Extracting EV (Exposure Value) from RAW Files

This guide explains how to extract and label your ambient images according to their EV values from the camera.

## Quick Start

```bash
# Extract exposure info from RAW files in a directory
python extract_exposure_info.py --dir data/Columbus/02488/

# Rename files with EV labels (dry run first)
python extract_exposure_info.py --dir data/Columbus/02488/ --rename --dry-run

# Actually rename the files
python extract_exposure_info.py --dir data/Columbus/02488/ --rename
```

## How EV is Extracted

The script extracts EV information from RAW file EXIF metadata:

1. **Direct Exposure Bias**: If the camera recorded exposure compensation/bias, it uses that directly
2. **Calculated from Settings**: If exposure bias isn't available, it calculates EV from:
   - ISO sensitivity
   - Aperture (f-stop)
   - Shutter speed
3. **Relative EV**: For exposure bracketing sequences, it calculates relative EV differences

## EV Calculation

EV is calculated using:
```
EV = log2(aperture² / shutter_speed) - log2(ISO/100) + exposure_bias
```

For bracketing sequences (same ISO/aperture), relative EV is:
```
relative_EV = log2(reference_shutter_speed / current_shutter_speed)
```

## Usage Examples

### 1. View Exposure Information

```bash
# Single file
python extract_exposure_info.py image.ARW

# All RAW files in directory
python extract_exposure_info.py --dir data/Columbus/02488/
```

Output:
```
Processing: DSC02477.ARW
  ISO: 400
  Aperture: 2.8
  Shutter Speed: 0.0167s
  Exposure Bias: -1.5 EV
  Base EV: 8.5
  EV: -1.5
```

### 2. Save Exposure Info to JSON

```bash
python extract_exposure_info.py --dir data/Columbus/02488/ --output exposure_info.json
```

### 3. Rename Files with EV Labels

```bash
# Dry run (see what would happen)
python extract_exposure_info.py --dir data/Columbus/02488/ --rename --dry-run

# Actually rename files
python extract_exposure_info.py --dir data/Columbus/02488/ --rename
```

Files will be renamed like:
- `DSC02477.ARW` → `DSC02477_ev-1.5.ARW`
- `DSC02478.ARW` → `DSC02478_ev-1.0.ARW`
- `DSC02479.ARW` → `DSC02479_ev+0.0.ARW`
- `DSC02480.ARW` → `DSC02480_ev+1.0.ARW`
- `DSC02481.ARW` → `DSC02481_ev+1.5.ARW`

### 4. Copy Files with EV Labels

```bash
# Copy to new directory with EV labels
python extract_exposure_info.py --dir data/Columbus/02488/ --rename --output-dir preprocessed_data/Columbus/02488/
```

## Integration with Preprocessing

After extracting EV, you can use the labeled files with your preprocessing pipeline:

```bash
# 1. Extract and label RAW files
python extract_exposure_info.py --dir data/Columbus/02488/ --rename

# 2. Preprocess with EV labels in filenames
python batch_preprocess_raw.py data/ preprocessed_data/
```

The preprocessed PNGs will have EV in their filenames, making it easy to organize your exposure stacks.

## Understanding EV Values

- **EV 0.0**: Base/normal exposure
- **EV -1.5**: 1.5 stops underexposed (darker)
- **EV +1.5**: 1.5 stops overexposed (brighter)

For exposure bracketing, typical sequences:
- 3-shot: `[-1.0, 0.0, +1.0]`
- 5-shot: `[-2.0, -1.0, 0.0, +1.0, +2.0]`
- 5-shot (common): `[-1.5, -1.0, 0.0, +1.0, +1.5]`
- 5-shot (wide range): `[-6, -3, 0, +3, +6]` (3-stop intervals)

## Troubleshooting

### No EXIF Data Available

If the script can't extract exposure info:
1. **Install exifread**: `pip install exifread`
2. **Check RAW format**: Some formats may not have full EXIF support
3. **Manual labeling**: You can manually rename files based on your bracketing sequence

### Incorrect EV Values

If EV values seem wrong:
1. Check if exposure bracketing was used (should have consistent differences)
2. Verify camera settings (some cameras may not record exposure bias correctly)
3. Use relative EV calculation (compares shutter speeds within the sequence)

### Alternative: Manual Labeling

If automatic extraction doesn't work, you can manually label based on your bracketing sequence:

```bash
# For a 5-shot bracket: -1.5, -1.0, 0.0, +1.0, +1.5
# Rename files in order (darkest to brightest or vice versa)
mv DSC02477.ARW DSC02477_ev-1.5.ARW
mv DSC02478.ARW DSC02478_ev-1.0.ARW
mv DSC02479.ARW DSC02479_ev+0.0.ARW
mv DSC02480.ARW DSC02480_ev+1.0.ARW
mv DSC02481.ARW DSC02481_ev+1.5.ARW
```

## Notes

- EV values are relative to the base exposure (usually 0.0)
- For exposure bracketing, EV differences should be consistent (e.g., 0.5 or 1.0 stops)
- The script handles both positive and negative EV values
- Filenames use format: `ev+1.5` or `ev-1.0` for clarity

