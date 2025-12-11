# Flambient Fusion Model - Inference Guide

This guide explains how to use the trained Flambient Fusion Model for inference on new exposure stacks.

## Table of Contents

1. [Single Folder Inference](#single-folder-inference)
2. [Batch Inference](#batch-inference)
3. [Expected Folder Layout](#expected-folder-layout)
4. [Exposure Stack Detection](#exposure-stack-detection)
5. [Output Files](#output-files)
6. [Model Export](#model-export)
7. [Web API (Stub)](#web-api-stub)

---

## Single Folder Inference

Run inference on a single folder containing exposure stacks:

```bash
python tools/infer.py \
  --checkpoint checkpoints/best_model.pt \
  --input-dir /path/to/room_01 \
  --output-dir /path/to/output/room_01 \
  --config train/config.yaml \
  --device cuda
```

### Arguments

- `--checkpoint` (required): Path to trained model checkpoint (.pt file)
- `--input-dir` (required): Directory containing ambient and flash exposure images
- `--output-dir` (required): Directory where results will be saved
- `--config` (optional): Path to training config.yaml (for model parameters)
- `--device` (optional): Device override (`cuda`, `cpu`, `cuda:0`, etc.)

---

## Batch Inference

Process multiple rooms/listings in batch:

```bash
python tools/batch_infer.py \
  --root-input-dir /path/to/dataset_inference \
  --root-output-dir /path/to/output \
  --checkpoint checkpoints/best_model.pt \
  --config train/config.yaml \
  --skip-existing
```

### Arguments

- `--root-input-dir` (required): Root directory containing room folders
- `--root-output-dir` (required): Root output directory
- `--checkpoint` (required): Path to model checkpoint
- `--config` (optional): Path to config.yaml
- `--device` (optional): Device override
- `--pattern` (optional): Glob pattern for image files (e.g., `*.png`)
- `--skip-existing`: Skip folders that already have output files

### Folder Structure

The batch inference tool expects a structure like:

```
dataset_inference/
  listing_001/
    room_01/
      ev-1.5.png
      ev-1.0.png
      ev+0.0.png
      flash_01.png
      flash_02.png
    room_02/
      ...
  listing_002/
    room_01/
      ...
```

The tool will recursively find leaf folders containing images and process each one.

---

## Expected Folder Layout

### Input Directory

Place your exposure images in a single folder. The tool will automatically detect and organize them:

```
room_01/
  ev-1.5.png          # Ambient exposure (darkest)
  ev-1.0.png          # Ambient exposure
  ev+0.0.png          # Ambient exposure
  ev+1.0.png          # Ambient exposure
  ev+1.5.png          # Ambient exposure (brightest)
  flash_01.png       # Flash exposure
  flash_02.png       # Flash exposure
  flash_03.png       # Flash exposure
```

### Supported Formats

- PNG (8-bit or 16-bit)
- TIFF/TIF (8-bit or 16-bit)
- JPG/JPEG (8-bit only, for debugging)

**Note**: For best results, use 16-bit linear PNG files (same format as training data).

---

## Exposure Stack Detection

The inference processor automatically detects and organizes exposures:

### Ambient Detection

- Files containing `ambient` in the filename
- Files with exposure indicators (`ev-`, `ev+`, `bracket`)
- Files without `flash` or `strobe` in the filename

Ambient exposures are sorted by mean luminance (darkest → brightest).

### Flash Detection

- Files containing `flash`, `strobe`, `flash_`, or `_flash` in the filename

Flash exposures are sorted by mean luminance or filename index.

### Handling Missing Exposures

- If fewer ambient exposures than `n_ambient`, the last image is duplicated
- If more ambient exposures than `n_ambient`, evenly spaced samples are selected
- If no flash exposures, a zero tensor is used (model handles no-flash gracefully)

---

## Output Files

After inference, the following files are saved to the output directory:

### `final_16bit.png`

- **Format**: 16-bit linear PNG
- **Purpose**: Archival quality output
- **Color Space**: Linear RGB (no gamma)
- **Use Case**: Further post-processing, HDR workflows

### `final_preview_srgb.png`

- **Format**: 8-bit sRGB PNG
- **Purpose**: Quick preview/visualization
- **Color Space**: sRGB (gamma 2.2 applied)
- **Use Case**: Immediate viewing, sharing

### `base_linear_16bit.png` (optional)

- **Format**: 16-bit linear PNG
- **Purpose**: Base output before tone mapping
- **Color Space**: Linear RGB
- **Use Case**: Debugging, understanding model behavior

### `tone_map.npy` (optional)

- **Format**: NumPy array
- **Purpose**: Tone mapping coefficients (a, b grids)
- **Use Case**: Analysis, visualization of tone mapping

---

## Model Export

Export trained models for deployment:

### TorchScript Export

```python
from inference.export import export_torchscript

export_torchscript(
    model_checkpoint="checkpoints/best_model.pt",
    config_path="train/config.yaml",
    out_path="models/flambient_traced.pt",
    device="cuda",
)
```

Or use the command line (if you create a wrapper script):

```bash
python -c "
from inference.export import export_torchscript
export_torchscript(
    'checkpoints/best_model.pt',
    'train/config.yaml',
    'models/flambient_traced.pt'
)
"
```

### ONNX Export

```python
from inference.export import export_onnx

export_onnx(
    model_checkpoint="checkpoints/best_model.pt",
    config_path="train/config.yaml",
    out_path="models/flambient.onnx",
    opset=17,
)
```

**Note**: ONNX export requires `onnx` and `onnxruntime` packages:
```bash
pip install onnx onnxruntime
```

---

## Web API (Stub)

A minimal web API stub is provided for integration:

### FastAPI (Recommended)

```bash
pip install fastapi uvicorn
python serve/app_stub.py
```

API will be available at `http://localhost:8000`

- Documentation: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`
- Inference: `POST http://localhost:8000/infer-folder`

### Flask (Alternative)

```bash
pip install flask
python serve/app_stub.py
```

API will be available at `http://localhost:8000`

### Example Request

```bash
curl -X POST "http://localhost:8000/infer-folder" \
  -H "Content-Type: application/json" \
  -d '{
    "input_dir": "/path/to/input",
    "output_dir": "/path/to/output",
    "checkpoint": "/path/to/checkpoint.pt",
    "config": "/path/to/config.yaml"
  }'
```

---

## Python API

You can also use the inference API directly in Python:

```python
from inference.api import run_inference

result = run_inference(
    model_checkpoint="checkpoints/best_model.pt",
    input_dir="/path/to/room_01",
    output_dir="/path/to/output/room_01",
    config_path="train/config.yaml",
    device="cuda",
)

print(f"Processed {result['n_ambient_loaded']} ambient exposures")
print(f"Processed {result['n_flash_loaded']} flash exposures")
```

---

## Troubleshooting

### "No image files found"

- Check that your input directory contains image files
- Verify file extensions are supported (.png, .tiff, .jpg, etc.)
- Ensure files are readable

### "Checkpoint not found"

- Verify the checkpoint path is correct
- Check that the checkpoint file exists and is readable

### "CUDA out of memory"

- Reduce image resolution in config
- Use CPU instead: `--device cpu`
- Process images in smaller batches

### "Model parameter mismatch"

- Ensure you're using the same config.yaml as during training
- Check that model architecture matches checkpoint

---

## Notes

- The inference pipeline uses the **same normalization** as training (no divergence)
- Both flash-present and no-flash scenes are handled gracefully
- Code runs on CPU-only systems (just slower)
- All modules are importable without side effects

