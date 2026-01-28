# HDRNet Manual: A Beginner-Friendly Guide

This guide explains how the HDRNet module works in simple terms. No PhD required!

---

## Table of Contents

1. [What Does This Code Do?](#what-does-this-code-do)
2. [The Big Picture](#the-big-picture)
3. [Understanding the Input Data](#understanding-the-input-data)
4. [How the Neural Network Works](#how-the-neural-network-works)
5. [The Bilateral Grid (The Secret Sauce)](#the-bilateral-grid-the-secret-sauce)
6. [Training the Model](#training-the-model)
7. [Using the Trained Model](#using-the-trained-model)
8. [File-by-File Breakdown](#file-by-file-breakdown)
9. [Quick Start Commands](#quick-start-commands)
10. [Troubleshooting](#troubleshooting)

---

## What Does This Code Do?

**In one sentence:** This code teaches a computer to edit photos like a professional photographer.

**The longer version:**
- You have RAW photos from a camera (the "before")
- You have professionally edited JPEGs (the "after")
- This code learns the relationship between them
- Once trained, it can automatically edit new photos in the same style

Think of it like teaching someone to cook by showing them ingredients (RAW) and finished dishes (JPEG). Eventually, they learn to make the dish themselves!

---

## The Big Picture

### The 5-Stage Pipeline

Your `imagen` project has 5 stages. HDRNet is Stage 5:

```
Stage 1: INGEST      → Find and organize all your photos
Stage 2: PREPROCESS  → Convert RAW files to a format the computer understands
Stage 3: TARGETS     → Prepare the "answer key" (edited JPEGs)
Stage 4: DATALOADER  → Package everything for the neural network
Stage 5: HDRNET      → Train the neural network to learn photo editing ← YOU ARE HERE
```

### What Goes In, What Comes Out

```
INPUT (what the network sees):
┌─────────────────────────────────────────────────────────┐
│  Ambient Stack     Flash Stack      Lights-On Stack    │
│  (5 exposures)     (1-2 images)     (0-2 images)       │
│                                                         │
│  [dark] [dim] [normal] [bright] [very bright]          │
│         ↓           ↓              ↓                   │
│    Different exposures of the SAME scene               │
└─────────────────────────────────────────────────────────┘
                           ↓
                    ┌──────────────┐
                    │   HDRNet     │
                    │  (the brain) │
                    └──────────────┘
                           ↓
OUTPUT (what the network produces):
┌─────────────────────────────────────────────────────────┐
│           One beautifully edited photo                  │
│        (looks like what a pro would create)            │
└─────────────────────────────────────────────────────────┘
```

---

## Understanding the Input Data

### Why Multiple Exposures?

Real estate photographers take multiple photos of each scene:

1. **Ambient Stack (5 photos at different brightness levels)**
   - Very dark (-6 EV): Shows bright windows without blowing out
   - Dark (-3 EV): Captures some interior detail
   - Normal (0 EV): Balanced exposure
   - Bright (+3 EV): Shows shadow details
   - Very bright (+6 EV): Reveals details in dark corners

2. **Flash Stack (1-2 photos)**
   - Same scene but lit with a flash
   - Reveals textures and colors the ambient light missed

3. **Lights-On Stack (0-2 photos)**
   - Scene with interior lights turned on
   - Creates a "lived-in" warm feeling

### The Problem of Variable Lengths

Here's a tricky part: not every scene has the same number of photos!

- Scene A might have: 5 ambient + 2 flash + 0 lights-on = 7 photos
- Scene B might have: 5 ambient + 1 flash + 2 lights-on = 8 photos

Our code handles this with **Set Encoders** (explained below).

---

## How the Neural Network Works

### The Overall Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         HDRNet Architecture                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   INPUTS                    PROCESSING                    OUTPUT    │
│   ───────                   ──────────                    ──────    │
│                                                                      │
│   Ambient  ──→ [Set Encoder] ──┐                                    │
│   (5 imgs)                     │                                    │
│                                ├──→ [Low-Res Network] ──→ Grid     │
│   Flash    ──→ [Set Encoder] ──┤         │                Coeffs   │
│   (1-2 imgs)                   │         │                  │       │
│                                │         ↓                  │       │
│   Lights   ──→ [Set Encoder] ──┘    Reference              │       │
│   (0-2 imgs)                        Image                   │       │
│                                       │                     │       │
│                                       ↓                     ↓       │
│                               [Guide Map] ──→ [Bilateral Slice]     │
│                                                     │               │
│                                                     ↓               │
│                                              Final Image            │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Step-by-Step Walkthrough

#### Step 1: Set Encoding (Handling Variable Input Sizes)

**Problem:** We have different numbers of images per scene.
**Solution:** Compress each stack into a fixed-size summary.

```
Example: Ambient Stack with 5 images
─────────────────────────────────────
Image 1 ──→ [CNN] ──→ Features (128 numbers)  ─┐
Image 2 ──→ [CNN] ──→ Features (128 numbers)   │
Image 3 ──→ [CNN] ──→ Features (128 numbers)   ├──→ [Attention] ──→ Single Summary
Image 4 ──→ [CNN] ──→ Features (128 numbers)   │                   (128 numbers)
Image 5 ──→ [CNN] ──→ Features (128 numbers)  ─┘
```

**What is "Attention"?**
- Not all images are equally useful
- Attention learns which images matter most
- It's like asking "which photo should I pay attention to?"
- The network might learn: "The 0 EV image is usually most important"

**Code location:** `model/set_encoder.py`

#### Step 2: Reference Selection

**Problem:** We need one "base" image to transform.
**Solution:** Pick the middle ambient exposure (usually the 0 EV shot).

```python
# Simplified logic:
middle_idx = num_ambient_images // 2  # Integer division
reference = ambient_images[middle_idx]
```

**Why the middle one?** It's typically the most balanced exposure.

**Code location:** `model/lowres_net.py` → `ReferenceSelector`

#### Step 3: Low-Resolution Processing

**Problem:** Processing full-resolution images (6000x4000 pixels) is slow.
**Solution:** Work with a tiny version (256x256) to figure out the edits.

```
Full Resolution: 6000 x 4000 = 24,000,000 pixels (slow!)
Low Resolution:   256 x  256 =     65,536 pixels (fast!)
```

The low-res network combines:
- The set summaries (what's in the scene)
- A downscaled reference image (the spatial layout)

Output: A "recipe" for editing called **bilateral grid coefficients**.

**Code location:** `model/lowres_net.py`

#### Step 4: The Bilateral Grid (The Magic Part)

This is the clever innovation from the original paper. Let me explain it simply.

**Code location:** `model/bilateral_grid.py`

---

## The Bilateral Grid (The Secret Sauce)

### What's the Problem It Solves?

Traditional image processing has a dilemma:
- **Global edits** (same adjustment everywhere): Fast but looks unnatural
- **Per-pixel edits** (different adjustment for each pixel): Natural but slow

### The Bilateral Grid Solution

Imagine a 3D box where:
- X-axis = horizontal position in image
- Y-axis = vertical position in image
- Z-axis = brightness level

```
         Brightness
            ↑
            │    ┌─────────────────┐
            │   /                 /│
            │  /                 / │
            │ /                 /  │
            │┌─────────────────┐   │
            ││                 │   │
            ││  Each cube      │   │
            ││  contains an    │  /
            ││  "edit recipe"  │ /
            │└─────────────────┘/
            └──────────────────────→ X position
           /
          /
         ↙ Y position
```

**Key insight:** Pixels that are:
- Close together spatially, AND
- Similar in brightness

...should be edited the same way!

### The "Edit Recipe" (Affine Transform)

Each cell in the grid contains 12 numbers that describe how to transform a pixel:

```
For each output color (R, G, B), we have 4 numbers:
- How much of the input Red to use
- How much of the input Green to use
- How much of the input Blue to use
- A constant to add (brightness offset)

Total: 3 colors × 4 numbers = 12 coefficients
```

Example transformation:
```
New_Red   = 0.9 × Old_Red + 0.1 × Old_Green + 0.0 × Old_Blue + 0.05
New_Green = 0.1 × Old_Red + 0.8 × Old_Green + 0.1 × Old_Blue + 0.02
New_Blue  = 0.0 × Old_Red + 0.2 × Old_Green + 0.9 × Old_Blue + 0.01
```

### The Guide Map

**Problem:** How do we know which Z-slice (brightness level) to use for each pixel?

**Solution:** Create a "guide map" - a grayscale image where:
- Dark pixels → use low Z values
- Bright pixels → use high Z values

The guide map can be:
- Simple: Just the brightness of the input image
- Learned: A small neural network that figures out the best mapping

**Code location:** `model/bilateral_grid.py` → `GuideMapNet`

### Bilateral Slicing (Putting It Together)

For each pixel in the full-resolution image:

1. Look up its (x, y) position
2. Look up its brightness from the guide map → z
3. Go to position (x, y, z) in the bilateral grid
4. Grab the 12 coefficients (interpolating between nearby cells)
5. Apply the affine transform to get the output color

```python
# Pseudocode for one pixel
x, y = pixel_position
z = guide_map[y, x]  # Brightness value

# Get coefficients (with interpolation)
coeffs = bilateral_grid.sample(x, y, z)  # Returns 12 numbers

# Apply transform
old_rgb = input_image[y, x]  # [R, G, B]
new_R = coeffs[0]*old_rgb[0] + coeffs[1]*old_rgb[1] + coeffs[2]*old_rgb[2] + coeffs[3]
new_G = coeffs[4]*old_rgb[0] + coeffs[5]*old_rgb[1] + coeffs[6]*old_rgb[2] + coeffs[7]
new_B = coeffs[8]*old_rgb[0] + coeffs[9]*old_rgb[1] + coeffs[10]*old_rgb[2] + coeffs[11]
```

### Why Is This Fast?

- The grid is small (16 × 16 × 8 = 2,048 cells)
- We only run the neural network on low-resolution images
- The full-resolution slicing is just table lookups (very fast!)

---

## Training the Model

### What Is Training?

Training = showing the network many examples and adjusting its "brain" to get better.

```
Repeat many times:
1. Show the network some input images
2. Let it produce an output
3. Compare output to the "correct answer" (the professional edit)
4. Calculate how wrong it was (the "loss")
5. Adjust the network to be less wrong next time
```

### The Loss Functions

We use three ways to measure "wrongness":

#### 1. L1 Loss (Pixel Difference)
```
For each pixel: |network_output - correct_answer|
Sum them all up.
```
Simple but effective. "How different is each pixel?"

#### 2. Perceptual Loss (Does It Look Right?)
```
1. Feed both images through a pre-trained VGG network
2. Compare the internal features (not the pixels)
3. If features are similar, images "look" similar to humans
```
Catches differences that L1 might miss, like texture and style.

#### 3. SSIM Loss (Structural Similarity)
```
Measures:
- Are the bright/dark regions in the same places?
- Is the contrast similar?
- Are the structures aligned?
```
Ensures the image structure is preserved.

### Total Loss
```
Total Loss = 1.0 × L1_Loss + 0.1 × Perceptual_Loss + 0.1 × SSIM_Loss
```

The weights (1.0, 0.1, 0.1) can be adjusted in `config.yaml`.

**Code location:** `model/losses.py`

### The Training Loop

```python
for epoch in range(100):  # 100 passes through all data
    for batch in training_data:
        # Forward pass
        output = model(batch.ambient, batch.flash, batch.lights_on)

        # Calculate loss
        loss = criterion(output, batch.target)

        # Backward pass (calculate gradients)
        loss.backward()

        # Update weights
        optimizer.step()

    # Check progress on validation set
    val_loss = validate(model, val_data)

    # Save if this is the best model so far
    if val_loss < best_loss:
        save_model(model, "best_model.pt")
```

**Code location:** `trainer.py`

---

## Using the Trained Model

### Inference (Making Predictions)

Once trained, using the model is simple:

```python
# Load the trained model
model = load_model("best_model.pt")

# Process new images
output = model(ambient_images, flash_images, lights_on_images)

# Save the result
save_image(output, "edited_photo.png")
```

**Code location:** `inference.py`

### Exporting for Production

For deployment, we can convert the model to optimized formats:

- **TorchScript:** Fast execution in Python/C++
- **ONNX:** Run on different platforms (mobile, web, etc.)

**Code location:** `export.py`

---

## File-by-File Breakdown

### Configuration
| File | What It Does |
|------|--------------|
| `config.py` | Defines all the settings (grid size, learning rate, etc.) |
| `utils.py` | Helper functions (load files, count parameters, etc.) |

### Model Components
| File | What It Does |
|------|--------------|
| `model/set_encoder.py` | Compresses variable-length image sets into fixed summaries |
| `model/bilateral_grid.py` | The 3D grid and slicing operations |
| `model/lowres_net.py` | Predicts grid coefficients from low-res inputs |
| `model/hdrnet.py` | Combines everything into the complete model |
| `model/losses.py` | Measures how wrong the predictions are |

### Training & Inference
| File | What It Does |
|------|--------------|
| `train.py` | Sets up and runs training |
| `trainer.py` | The actual training loop |
| `inference.py` | Uses a trained model to edit new photos |
| `export.py` | Converts model for deployment |
| `cli.py` | Command-line interface for all operations |

---

## Quick Start Commands

### Training a Model

```bash
python -m hdrnet.cli train \
    --config config.yaml \
    --ingest-index ingestion_index.json \
    --inputs preprocessed-data \
    --targets target-data \
    --output hdrnet-output \
    --verbose
```

**What this does:**
1. Loads your preprocessed data
2. Trains for 100 epochs (configurable)
3. Saves checkpoints every 5 epochs
4. Saves the best model automatically

### Running Inference

```bash
python -m hdrnet.cli infer \
    --checkpoint hdrnet-output/checkpoints/best_model.pt \
    --config config.yaml \
    --ingest-index ingestion_index.json \
    --inputs preprocessed-data \
    --output predictions
```

**What this does:**
1. Loads the trained model
2. Processes each image group
3. Saves predicted edits as 16-bit PNGs

### Exporting the Model

```bash
python -m hdrnet.cli export \
    --checkpoint hdrnet-output/checkpoints/best_model.pt \
    --config config.yaml \
    --output model.pt \
    --format torchscript
```

---

## Troubleshooting

### "CUDA out of memory"

**Problem:** Your GPU doesn't have enough memory.

**Solutions:**
1. Process smaller images (reduce resolution in preprocessing)
2. Use `device: "cpu"` in config (slower but works)
3. Reduce `lowres_size` in config (default: 256)

### "No module named 'hdrnet'"

**Problem:** Python can't find the hdrnet package.

**Solution:** Run from the `imagen` directory:
```bash
cd /path/to/imagen
python -m hdrnet.cli train ...
```

### Training loss not decreasing

**Possible causes:**
1. Learning rate too high → Try `learning_rate: 1e-5`
2. Learning rate too low → Try `learning_rate: 1e-3`
3. Not enough data → Need more training examples
4. Bug in data loading → Check that inputs and targets match

### Output images look wrong

**Check these:**
1. Are inputs normalized to [0, 1] range?
2. Are targets also in [0, 1] range?
3. Is the model fully trained? (Check validation loss)

---

## Glossary

| Term | Simple Definition |
|------|-------------------|
| **Affine Transform** | A mathematical formula: `output = a*input + b` |
| **Attention** | A way to weigh which inputs are more important |
| **Bilateral Grid** | A 3D lookup table indexed by position and brightness |
| **Checkpoint** | A saved snapshot of the model during training |
| **CNN** | Convolutional Neural Network - good at understanding images |
| **Epoch** | One complete pass through all training data |
| **EV** | Exposure Value - measure of image brightness |
| **Gradient** | Direction to adjust weights to reduce error |
| **Guide Map** | Grayscale image that determines which grid slice to use |
| **Inference** | Using a trained model to make predictions |
| **Loss** | A number measuring how wrong the model is |
| **Perceptual Loss** | Loss based on how images "look" to humans |
| **SSIM** | Structural Similarity - measures if structures match |
| **Tensor** | A multi-dimensional array (think: 3D spreadsheet) |
| **Training** | Process of adjusting model weights using examples |

---

## Further Reading

- [Original HDRNet Paper](https://groups.csail.mit.edu/graphics/hdrnet/) - The SIGGRAPH 2017 paper this is based on
- [PyTorch Documentation](https://pytorch.org/docs/) - The deep learning framework we use
- [Bilateral Filters Explained](https://en.wikipedia.org/wiki/Bilateral_filter) - Background on bilateral filtering

---

*This manual was written to help you understand the code. If something is still confusing, that's okay! Deep learning is complex, and understanding comes with time and practice.*
