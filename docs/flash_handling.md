# Flash Image Handling

This document explains how the system handles listings with variable numbers of flash images.

## Current Behavior

### Training Dataset (`train/dataset.py`)

The `_load_and_stack_images()` function handles variable flash counts:

1. **More than `n_flash` images** (e.g., 5 flash images when `n_flash=3`):
   - **Action**: Takes only the first `n_flash` images
   - **Code**: `paths[:n_expected]` (line 269)
   - **Issue**: May not use the best/most representative flash images

2. **Fewer than `n_flash` images** (e.g., 1 flash image when `n_flash=3`):
   - **Action**: Pads by duplicating the last image
   - **Code**: Lines 276-279
   - **Example**: If you have 1 flash image, it becomes [flash1, flash1, flash1]

3. **No flash images**:
   - **Action**: Creates a zero tensor of shape `(3*n_flash, H, W)`
   - **Code**: Lines 384-386
   - **Sets**: `flash_available = 0.0`

### Inference Processor (`inference/processor.py`)

The `load_exposure_stack()` function handles variable flash counts:

1. **More than `n_flash` images**:
   - **Action**: Takes evenly spaced samples using `np.linspace()`
   - **Code**: Lines 209-211
   - **Better**: More representative sampling than training

2. **Fewer than `n_flash` images**:
   - **Action**: Pads by duplicating the last image
   - **Code**: Lines 212-214
   - **Same as training**: Last image is repeated

3. **No flash images**:
   - **Action**: Returns `flash_tensor = None`
   - **Sets**: `flash_available = False` in metadata

## Issues and Recommendations

### Issue 1: Training vs Inference Inconsistency

- **Training**: Takes first `n_flash` images
- **Inference**: Takes evenly spaced samples
- **Impact**: Model may see different flash distributions during training vs inference

**Recommendation**: Make training use evenly spaced sampling too, or document that training expects sorted flash images.

### Issue 2: Padding Strategy

- **Current**: Duplicates last image
- **Alternative**: Could use zero padding or interpolation
- **Impact**: Duplicating may introduce artifacts if flash images vary significantly

**Recommendation**: Consider using zero padding for flash (since model handles no-flash case) or document that flash images should be similar.

### Issue 3: No Smart Selection

- **Current**: Simple truncation or duplication
- **Better**: Could select best flash images based on:
  - Brightness/exposure levels
  - Image quality metrics
  - Coverage of different flash intensities

## Example Scenarios

### Scenario 1: Listing with 5 Flash Images (n_flash=3)

**Training**:
- Uses: `[flash_001.png, flash_002.png, flash_003.png]`
- Ignores: `flash_004.png, flash_005.png`

**Inference**:
- Uses: `[flash_001.png, flash_003.png, flash_005.png]` (evenly spaced)
- Ignores: `flash_002.png, flash_004.png`

### Scenario 2: Listing with 1 Flash Image (n_flash=3)

**Both Training and Inference**:
- Uses: `[flash_001.png, flash_001.png, flash_001.png]` (duplicated)

### Scenario 3: Listing with 0 Flash Images

**Training**:
- Uses: Zero tensor `(3*n_flash, H, W)` filled with zeros
- Sets: `flash_available = 0.0`

**Inference**:
- Uses: `flash_tensor = None`
- Sets: `flash_available = False`

## Best Practices

1. **For Training Data**:
   - Sort flash images by filename or exposure level
   - Ensure consistent naming (e.g., `flash_001.png`, `flash_002.png`)
   - If you have more than `n_flash` images, the first ones will be used

2. **For Inference**:
   - Flash images will be automatically sampled evenly if you have more than `n_flash`
   - Ensure flash images are named consistently (contain "flash" in filename)

3. **Model Configuration**:
   - Set `n_flash` to match your typical number of flash images
   - Model can handle 0 flash images (no-flash mode)
   - Model can handle variable numbers, but behavior differs between training/inference

## Future Improvements

1. **Unified Sampling Strategy**: Make training and inference use the same sampling method
2. **Smart Flash Selection**: Select best flash images based on quality metrics
3. **Flexible Model**: Support variable `n_flash` per sample (requires dynamic model architecture)
4. **Better Padding**: Use interpolation or zero-padding instead of duplication

