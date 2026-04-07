# 🛰️ SWIR Satellite Image Super-Resolution

A modular PyTorch pipeline for enhancing the spatial resolution of
**Short-Wave Infrared (SWIR)** satellite imagery (INSAT-3DR) using deep learning.

---

## 📖 Project Overview

Satellite SWIR bands typically have lower spatial resolution than visible bands.
This project trains and evaluates three super-resolution models on single-band
SWIR imagery at a configurable scale factor (default **×4**):

| Model | Description |
|-------|-------------|
| **SRCNN** | Super-Resolution CNN — lightweight 3-layer baseline (Dong et al. 2014) |
| **U-Net** | Encoder-decoder with skip connections and residual learning |
| **USRCN** | U-Net variant with self-attention at the bottleneck |

All three are **refinement networks**: they receive a bicubic-upsampled LR image
(same spatial size as the HR target) and learn to sharpen it.

**Key capabilities:**
- Sequential training of all 3 models via a single `train_all.py` script
- Patch-based training on INSAT-3DR HDF5 imagery
- Sliding-window inference with tent-weight (Hann) blending
- PSNR & SSIM evaluation
- AMP (fp16) training for GPU efficiency
- Side-by-side LR / SR / difference visualisation saved as PNG
- Fully config-file driven — no source code changes needed

---

## 📂 Project Structure

```
project isro/
│
├── configs/
│   └── config.yaml            # Central config (paths, training, model)
│
├── data/
│   ├── raw/                   # Raw INSAT-3DR HDF5 files → git-ignored
│   ├── processed/             # Preprocessed NumPy arrays → git-ignored
│   └── patches/               # HDF5 HR/LR patch pairs → git-ignored
│
├── src/
│   ├── data/
│   │   ├── preprocess.py      # Load & normalise HDF5/GeoTIFF files
│   │   ├── patch_generator.py # Extract & save HR/LR patch pairs
│   │   └── dataset.py         # PyTorch Dataset + DataLoader factory
│   │
│   ├── models/
│   │   ├── srcnn.py           # SRCNN architecture
│   │   ├── unet.py            # U-Net architecture
│   │   ├── usrcn.py           # USRCN (U-Net + self-attention)
│   │   └── __init__.py        # Model registry + build_model()
│   │
│   ├── training/
│   │   ├── engine.py          # train_one_epoch() & validate()
│   │   └── loss.py            # L1 + SSIM combined loss
│   │
│   └── utils/
│       ├── config_loader.py   # OmegaConf YAML loader
│       ├── logger.py          # Logging setup
│       ├── seed.py            # Reproducibility seed setter
│       └── checkpoint.py      # Save / load model checkpoints
│
├── outputs/
│   ├── checkpoints/
│   │   ├── srcnn/             # best.pth, latest.pth
│   │   ├── unet/              # best.pth, latest.pth
│   │   └── usrcn/             # best.pth, latest.pth
│   ├── predictions/
│   │   ├── srcnn/             # <stem>_sr.npy, <stem>_comparison.png
│   │   ├── unet/
│   │   └── usrcn/
│   ├── logs/
│   │   └── train_all.log
│   └── results/
│       ├── training_metrics.json
│       └── prediction_manifest.json
│
├── tests/                     # Unit tests
├── train_all.py               # ✅ Main entry point — train & predict all models
├── configs/config.yaml
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Setup

### 1. Create conda environment

```bash
conda create -n isro python=3.10
conda activate isro
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Verify GPU availability

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 🗂️ Data Preparation

### Step 1 — Place raw SWIR imagery

Copy your INSAT-3DR `.h5` files into `data/raw/`.

### Step 2 — Generate patches

```bash
# Training patches
python -m src.data.patch_generator --config configs/config.yaml --split train

# Validation patches
python -m src.data.patch_generator --config configs/config.yaml --split val
```

> Creates `data/patches/train.h5` and `data/patches/val.h5`.

---

## 🚀 Training & Prediction — `train_all.py`

`train_all.py` is the single entry point. It trains models sequentially and
then runs sliding-window inference on all `.h5` files in `data/raw/`.

### Train all 3 models (default — 10 / 3 / 3 epochs)

```bash
python train_all.py
```

### Train a single model

```bash
python train_all.py --models srcnn
python train_all.py --models unet
python train_all.py --models usrcn
```

### Train a subset of models

```bash
python train_all.py --models srcnn unet
```

### Prediction only (skip training — needs existing checkpoints)

```bash
# All 3 models
python train_all.py --skip-train

# Single model
python train_all.py --models srcnn --skip-train
python train_all.py --models unet  --skip-train
python train_all.py --models usrcn --skip-train
```

### Predict on a specific file or folder

```bash
# Single HDF5 file
python train_all.py --models srcnn --skip-train --predict-input "data/raw/your_file.h5"

# Folder of .npy files
python train_all.py --models srcnn --skip-train --predict-input "data/processed/"
```

### Override epochs

```bash
python train_all.py --epochs 20
```

### Training only (skip prediction)

```bash
python train_all.py --skip-predict
```

### Inference patch settings

```bash
# Recommended: overlap = half of patch-size to minimise boundary artefacts
python train_all.py --skip-train --patch-size 64 --overlap 32
```

---

## ⚡ Key Configuration (`configs/config.yaml`)

| Key | Default | Description |
|-----|---------|-------------|
| `data.patch_size` | `64` | HR patch size (pixels) |
| `data.scale_factor` | `4` | Upscaling factor |
| `data.stride` | `32` | Patch extraction stride |
| `training.epochs` | `5` | Global default epochs |
| `training.batch_size` | `16` | Global default batch size |
| `training.learning_rate` | `1e-4` | Initial learning rate |
| `training.amp` | `true` | Mixed-precision (fp16) |
| `training.scheduler` | `cosine` | `cosine` / `step` / `plateau` |
| `model_training.srcnn.epochs` | `10` | SRCNN-specific epoch override |
| `model_training.unet.epochs` | `3` | UNet-specific epoch override |
| `model_training.usrcn.epochs` | `3` | USRCN-specific epoch override |

Per-model overrides under `model_training.<name>` take priority over the
global `training` block. CLI `--epochs` takes the highest priority.

---

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **PSNR** | Peak Signal-to-Noise Ratio (higher = better, dB) |
| **SSIM** | Structural Similarity Index (0–1, higher = better) |

Results are saved to `outputs/results/training_metrics.json` after training
and `outputs/results/prediction_manifest.json` after inference.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📜 License

Developed for ISRO research purposes.
