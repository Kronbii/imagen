# imagen

> **Teach a neural network to edit photos like your photographer.**

`imagen` is an end-to-end ML data pipeline that ingests professional real estate photography sessions — bracketed RAW exposures + flash stacks paired with the photographer's final edited JPEGs — and produces a structured, color-accurate dataset for training an HDRNet model to replicate that editing style automatically.

```
RAW brackets + edited JPEG  ──▶  ingest  ──▶  preprocess  ──▶  targets  ──▶  HDRNet training
     (any camera)                  ↓              ↓               ↓
                               index.json    16-bit linear    linear sRGB
                                             PNG frames       target PNGs
```

---

## Why this exists

Professional architectural photographers shoot hundreds of brackets per session: ambient exposures at −6 / −3 / 0 / +3 / +6 EV, flash fills, and lights-on stacks — then hand-blend and grade everything in post. That per-session editing style is consistent but expensive to reproduce. `imagen` captures the before/after relationship at scale and feeds it into a bilateral-grid neural network (HDRNet) so the model learns to replicate the look automatically.

---

---

## Features

- 📂 **Smart ingestion** — automatically groups RAW brackets by timestamp, detects −6/−3/0/+3/+6 EV ambient brackets, flash fills, and lights-on stacks across any listing structure
- 🎨 **Color-accurate RAW decode** — full DNG color pipeline: OpcodeList2 polynomial linearization → WB + CameraCalibration2 → ForwardMatrix2 → Bradford D50→D65 → linear sRGB
- 📷 **Broad camera support** — Sony ARW via rawpy/LibRaw; Canon EOS R5 DNG 1.7 (JPEG XL tiles) via tifffile + imagecodecs fallback; CR2/CR3/NEF all handled
- 🔭 **Lens correction** — distortion, chromatic aberration, and vignetting via lensfun profiles
- 🖼️ **16-bit linear PNG outputs** — scene-referred, no gamma, ready for training
- ⚡ **Batch pipeline** — run all listings in one command with auto-resume on interrupt
- 🧠 **HDRNet training** — bilateral grid network (SIGGRAPH 2017) learns the photographer's editing style from the dataset

---

## Quick Start

```bash
git clone https://github.com/Kronbii/imagen
cd imagen
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Point `config.yaml` at your data, then run everything in one shot:

```bash
python pipeline.py --config config.yaml --out dataset-out/ --verbose
```

The pipeline auto-skips completed listings, so you can safely interrupt and resume at any time.

---

## How it works

### Input structure

```
/your/photos/
└── ListingName/
    ├── DSC02488.JPG        ← final edited JPEG  (the "target")
    ├── DSC02488.ARW        ←┐
    ├── DSC02489.ARW         │  ambient bracket  −6/−3/0/+3/+6 EV
    ├── DSC02490.ARW         │
    ├── DSC02491.ARW         │
    ├── DSC02492.ARW        ←┘
    ├── DSC02493.ARW        ←  flash exposure
    ├── DSC02494.ARW        ←┐
    ├── DSC02495.ARW        ←┘  lights-on stack (optional)
    └── ...
```

Supported RAW formats: `.ARW` `.CR2` `.CR3` `.NEF` `.DNG`

### Output structure

```
dataset-out/
└── ListingName/
    ├── ingestion_index.json
    ├── ingestion_metadata.json
    ├── preprocessed-data/
    │   └── DSC02488/
    │       ├── ambient_000.png   ← −6 EV, linear sRGB, 16-bit
    │       ├── ambient_001.png   ← −3 EV
    │       ├── ambient_002.png   ←  0 EV
    │       ├── ambient_003.png   ← +3 EV
    │       ├── ambient_004.png   ← +6 EV
    │       ├── flash_000.png
    │       ├── target.png        ← ground-truth target alongside frames
    │       └── manifest.json
    └── targets/
        └── DSC02488/
            ├── target.png        ← linearized JPEG, exact artistic values preserved
            └── manifest.json
```

### Color pipeline (DNG 1.7 / Canon EOS R5)

Canon EOS R5 DNGs from Adobe DNG Converter 16+ use JPEG XL tile compression that LibRaw cannot decode. `imagen` falls back to `tifffile` + `imagecodecs` and applies the full DNG spec §6.3 pipeline:

```
uint16 pixels
    │
    ▼  OpcodeList2 MapPolynomial (per-channel linearization, read from full-res sub-IFD)
    │
    ▼  WB = diag(1 / AsShotNeutral) × inv(CameraCalibration2)
    │
    ▼  ForwardMatrix2  →  XYZ D50
    │
    ▼  Bradford matrix  →  XYZ D65
    │
    ▼  IEC 61966-2-1   →  linear sRGB  float32
```

---

## Pipeline stages

| Stage | Command | What it does |
|-------|---------|--------------|
| **1 · Ingest** | `python ingest.py` | Scans listing, groups brackets by timestamp, detects EV pattern, classifies ambient/flash/lights-on |
| **2 · Preprocess** | `python -m preprocess.cli` | Decodes RAW → linear sRGB, applies lens correction, optional exposure normalization |
| **3 · Targets** | `python -m targets.cli` | Loads final JPEGs, strips gamma, preserves artistic values, saves 16-bit linear PNG |
| **4 · Train** | `python -m hdrnet.train` | Trains HDRNet bilateral grid model on the dataset |

Or run all four for every listing at once:

```bash
python pipeline.py --config config.yaml --out dataset-out/
```

Options:

```
--out PATH          Output root directory
--skip-existing     Resume — skip already-completed stages
--workers N         Parallel workers for preprocess/targets
--listing NAME      Process a single listing (useful for debugging)
--verbose           Detailed logging
```

---

## Training

Once the dataset is built, train HDRNet:

```bash
python -m hdrnet.train \
    --config config.yaml \
    --data-root dataset-out/
```

The model learns a per-pixel affine transform (via a bilateral grid) that maps the linear RAW bracket inputs to the photographer's edited output. At inference it runs in real-time.

Config knobs in `config.yaml`:

```yaml
hdrnet:
  model:
    grid_height: 16
    grid_width: 16
    grid_depth: 8
    set_encoder_type: "attention"   # handles variable-length bracket sets

  training:
    batch_size: 1
    learning_rate: 1e-4
    epochs: 100
    max_dim: 512                    # resize during training; increase for GPU
    l1_weight: 1.0
    perceptual_weight: 0.1
    ssim_weight: 0.1
```

---

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies:

| Package | Purpose |
|---------|---------|
| `rawpy >= 0.26.1` | RAW decode (Sony ARW, CR2, NEF, …) |
| `tifffile` + `imagecodecs` | Canon EOS R5 DNG 1.7 / JPEG XL fallback |
| `lensfunpy` | Lens distortion / CA / vignetting correction |
| `torch` | PyTorch — dataset and HDRNet training |
| `Pillow` | JPEG loading with ICC profile handling |
| `numpy` | Array math |

---

## Validation

After building the dataset, check everything loaded correctly:

```bash
python validate_pipeline.py \
    --ingest-index ingestion_index.json \
    --inputs preprocessed-data \
    --targets target-data \
    --samples 3
```

---

## Documentation

Detailed docs for each stage live in `doc/`:

- [doc/README_INGEST.md](doc/README_INGEST.md) — file scanning, bracket detection, grouping logic
- [doc/README_PREPROCESS.md](doc/README_PREPROCESS.md) — RAW decode, lens correction, exposure normalization
- [doc/README_TARGETS.md](doc/README_TARGETS.md) — JPEG linearization, ICC handling
- [doc/README_DATALOADER.md](doc/README_DATALOADER.md) — PyTorch dataset API
- [hdrnet/README.md](hdrnet/README.md) — HDRNet architecture walkthrough (beginner-friendly)

---

## Trained weights

This repository holds the pipeline and the training code only. The models I trained
with it, and the photography they were trained on, are not published and are not
covered by anything in this repository.

## References

- Gharbi et al., [*Deep Bilateral Learning for Real-Time Image Enhancement*](https://groups.csail.mit.edu/graphics/hdrnet/), SIGGRAPH 2017
- Adobe, [*Digital Negative (DNG) Specification 1.7*](https://helpx.adobe.com/content/dam/help/en/photoshop/pdf/dng_spec_1_7_0_0.pdf)
- IEC 61966-2-1 — sRGB colour space standard
