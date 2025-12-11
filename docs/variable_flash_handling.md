# Variable Flash Count Handling Implementation

This document describes the implementation of variable flash count handling using zero-padding and masking.

## Overview

The system now handles variable numbers of flash images per listing by:
1. **Auto-detecting** the maximum flash count in the dataset
2. **Zero-padding** flash images to `max_flash_frames`
3. **Creating a mask** indicating valid flash channels
4. **Applying the mask** to flash features before encoding

## Implementation Details

### Dataset Changes (`train/dataset.py`)

1. **Auto-detection of `max_flash_frames`**:
   ```python
   max_flash = max((len(scene['flash']) for scene in self.scenes if len(scene['flash']) > 0), default=0)
   self.max_flash_frames = max(max_flash, n_flash)  # At least n_flash
   ```

2. **Zero-padding instead of duplication**:
   - Flash images are loaded and zero-padded to `max_flash_frames`
   - Uses `zero_pad=True` in `_load_and_stack_images()`

3. **Flash mask creation**:
   ```python
   flash_mask = torch.zeros(3 * self.max_flash_frames, dtype=torch.float32)
   flash_mask[:3 * n_actual_flash] = 1.0  # 1 for valid, 0 for padded
   ```

4. **Return value includes `flash_mask`**:
   ```python
   result = {
       'flash_stack': flash,  # (3*max_flash_frames, H, W)
       'flash_mask': flash_mask,  # (3*max_flash_frames,)
       ...
   }
   ```

### Model Changes (`model/flambient_model.py`)

1. **Forward method accepts `flash_mask`**:
   ```python
   def forward(
       self,
       ambient_stack: torch.Tensor,
       flash_stack: torch.Tensor,
       flash_available: Optional[torch.Tensor] = None,
       lights_on: Optional[torch.Tensor] = None,
       flash_mask: Optional[torch.Tensor] = None,
   ):
   ```

2. **Mask application before encoding**:
   ```python
   if flash_mask is not None:
       flash_mask = flash_mask.view(1, -1, 1, 1)  # Broadcast shape
       flash_stack = flash_stack * flash_mask  # Zero out padded channels
   ```

3. **Flash encoder remains unchanged**:
   - Still processes `(B, 3*max_flash_frames, H, W)` input
   - Padded channels are already zeroed, so encoder learns to ignore them

### Trainer Changes (`train/trainer.py`)

1. **Extract and pass `flash_mask`**:
   ```python
   flash_mask = batch.get('flash_mask', None)
   if flash_mask is not None:
       flash_mask = flash_mask.to(self.device)
   
   final, base_linear, tone_map = self.model(
       ambient_stack,
       flash_stack,
       flash_available,
       lights_on,
       flash_mask=flash_mask,
   )
   ```

## Usage

### Training

The dataset automatically detects `max_flash_frames`:

```python
dataset = FlambientDataset(
    data_root='data/',
    n_ambient=5,
    n_flash=3,  # Used as minimum, max_flash_frames auto-detected
    max_flash_frames=None,  # Auto-detect (default)
)

# Or specify manually:
dataset = FlambientDataset(
    data_root='data/',
    n_ambient=5,
    n_flash=3,
    max_flash_frames=6,  # Manual override
)
```

### Model Initialization

The model should be initialized with `n_flash` set to `max_flash_frames`:

```python
# Get max_flash_frames from dataset
max_flash = dataset.max_flash_frames

# Initialize model
model = FlambientFusionModel(
    n_ambient=5,
    n_flash=max_flash,  # Use max_flash_frames
    ...
)
```

## Example Scenarios

### Scenario 1: Listing with 5 Flash Images (max_flash_frames=6)

- **Loaded**: 5 actual flash images
- **Padded**: 1 zero image
- **Flash stack**: `(3*6, H, W)` = `(18, H, W)`
- **Flash mask**: `[1,1,1, 1,1,1, 1,1,1, 1,1,1, 1,1,1, 0,0,0]` (15 ones, 3 zeros)

### Scenario 2: Listing with 1 Flash Image (max_flash_frames=6)

- **Loaded**: 1 actual flash image
- **Padded**: 5 zero images
- **Flash stack**: `(3*6, H, W)` = `(18, H, W)`
- **Flash mask**: `[1,1,1, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0]` (3 ones, 15 zeros)

### Scenario 3: Listing with 0 Flash Images

- **Loaded**: 0 flash images
- **Padded**: 6 zero images
- **Flash stack**: `(3*6, H, W)` = `(18, H, W)` (all zeros)
- **Flash mask**: `[0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0]` (all zeros)
- **flash_available**: `0.0`

## Benefits

1. **No information loss**: All flash images are used (not truncated)
2. **Consistent input size**: All samples have same flash stack dimensions
3. **Model learns to ignore padding**: Zero-padding + masking teaches model to ignore invalid channels
4. **Handles edge cases**: Works for 0, 1, or many flash images
5. **Backward compatible**: Still works with fixed `n_flash` if `max_flash_frames=None`

## Migration Notes

- Existing code with fixed `n_flash` will continue to work
- Set `max_flash_frames=None` (default) to auto-detect
- Model `n_flash` should match dataset `max_flash_frames`
- `flash_mask` is optional - model handles `None` gracefully

