# Stage 4: PyTorch Data Loading

## Overview

Stage 4 loads preprocessed data from Stage 2 (RAW inputs) and Stage 3 (targets) into PyTorch tensors. This is a minimal, clean data loading module with no alignment, fusion, masking, augmentation, or learning logic.

## Purpose

- Load preprocessed 16-bit linear PNGs into PyTorch tensors
- Handle variable-length sets (Na, Nf, Nl can differ per group)
- Provide deterministic, structured data access
- Support both list-based and padded batching

## Usage

### Basic Usage

```python
from dataloader import MultiSetDataset, create_dataloader

# Create dataset
dataset = MultiSetDataset(
    ingest_index_path="ingestion_index.json",
    inputs_root="preprocessed-data",
    targets_root="target-data"
)

# Create dataloader
dataloader = create_dataloader(
    dataset,
    batch_size=1,  # Use 1 for variable-length sets
    shuffle=False,
    num_workers=0
)

# Iterate over data
for batch in dataloader:
    # batch is a list of samples (since sets have variable length)
    for sample in batch:
        ambient = sample["ambient"]      # (Na, C, H, W)
        flash = sample["flash"]          # (Nf, C, H, W)
        lights_on = sample["lights_on"]  # (Nl, C, H, W)
        target = sample["target"]        # (C, H, W)
        meta = sample["meta"]           # dict with metadata
```

### Padded Batching

If you want to batch samples with padding:

```python
dataloader = create_dataloader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=2,
    use_padded_collate=True  # Enable padding
)

for batch in dataloader:
    # batch is a dict with stacked tensors
    ambient = batch["ambient"]      # (B, max_Na, C, H, W)
    flash = batch["flash"]          # (B, max_Nf, C, H, W)
    lights_on = batch["lights_on"]  # (B, max_Nl, C, H, W)
    target = batch["target"]        # (B, C, H, W)
    meta = batch["meta"]            # List of dicts
```

## Data Format

Each sample (group) returns a dictionary:

```python
{
    "ambient": Tensor,      # Shape: (Na, 3, H, W), dtype: float32, range: [0, 1]
    "flash": Tensor,        # Shape: (Nf, 3, H, W), dtype: float32, range: [0, 1]
    "lights_on": Tensor,    # Shape: (Nl, 3, H, W), dtype: float32, range: [0, 1]
    "target": Tensor,       # Shape: (3, H, W), dtype: float32, range: [0, 1]
    "meta": {
        "group_id": str,
        "num_ambient": int,
        "num_flash": int,
        "num_lights_on": int,
        "height": int,
        "width": int,
        "listing": str,
        "final_jpg": str
    }
}
```

Where:
- `Na`, `Nf`, `Nl` can differ per sample
- `C = 3` (RGB)
- `H`, `W` are consistent within a group
- All values are `float32` in range `[0, 1]`

## Input Structure

The dataset expects:

```
inputs_root/
└── <group_id>/
    ├── ambient/
    │   ├── frame_000.png
    │   ├── frame_001.png
    │   └── ...
    ├── flash/
    │   └── ...
    └── lights_on/
        └── ...

targets_root/
└── <group_id>/
    └── target.png
```

## Module Structure

```
dataloader/
├── __init__.py          # Public API
├── dataset.py           # MultiSetDataset class
├── loader.py            # DataLoader factory
├── io.py                # PNG loading utilities
├── collate.py           # Custom collate functions
└── utils.py             # Helper functions
```

## Key Features

1. **Deterministic**: Groups and files are sorted deterministically
2. **Variable Length**: Handles different Na/Nf/Nl per sample
3. **Error Handling**: Clear errors for missing files
4. **Empty Sets**: Returns empty tensors for missing sets
5. **Shape Validation**: Ensures consistent shapes within groups
6. **Metadata**: Passes through ingestion index metadata

## Error Handling

- **Missing target**: Raises `FileNotFoundError` (targets are mandatory)
- **Missing set directory**: Returns empty tensor `(0, 3, H, W)`
- **Empty set directory**: Returns empty tensor `(0, 3, H, W)`
- **Shape mismatch**: Raises `ValueError` with clear message
- **Invalid PNG**: Raises appropriate error with file path

## Dependencies

- `torch`: PyTorch
- `torchvision`: PyTorch vision utilities
- `pillow`: PNG loading
- `numpy`: Array operations

## Notes

- This module is **ONLY** for data loading
- No alignment, fusion, masking, or augmentation
- No learning logic or model code
- Preserves variable-length nature of sets
- Deterministic and reproducible

