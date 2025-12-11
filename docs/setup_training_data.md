# Setting Up Training Data

This guide walks you through the complete process of preparing your preprocessed data for training.

## Current State

You have preprocessed data in `preprocessed-data/` with structure:
```
preprocessed-data/
  Columbus/
    02488/
      DSC02477.png
      DSC02478.png
      ...
      DSC02488.JPG
  Decatur/
    02150/
      ...
  Degrawf/
    05500/
      ...
```

## Step-by-Step Process

### Step 1: Label Images

Label all images according to EV values and flash numbering:

```bash
# Dry run first to see what will happen
python label_preprocessed_images.py preprocessed-data/

# Actually label all images
python label_preprocessed_images.py preprocessed-data/ --no-dry-run
```

This will:
- Label 5 ambient images as `ev-6`, `ev-3`, `ev+0`, `ev+3`, `ev+6`
- Label flash images as `flash_01`, `flash_02`, etc.
- Rename JPG files to `target.png`

### Step 2: Organize for Training

The training pipeline expects one of two structures:

#### Option A: Structured Format (Recommended)
```
data/
  train/
    scene_001/
      ambient/
        ev-6.png
        ev-3.png
        ev+0.png
        ev+3.png
        ev+6.png
      flash/
        flash_01.png
        flash_02.png
        flash_03.png
      target.png
    scene_002/
      ...
  val/
    scene_101/
      ...
```

#### Option B: Flat Format
```
data/
  train/
    scene_001/
      ev-6.png
      ev-3.png
      ev+0.png
      ev+3.png
      ev+6.png
      flash_01.png
      flash_02.png
      target.png
    scene_002/
      ...
```

### Step 3: Create Train/Val Split

Split your listings into training and validation sets.

### Step 4: Update Config

Update `train/config.yaml` with your data paths.

## Quick Start Script

A helper script can automate steps 1-3. Would you like me to create it?

