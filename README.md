# 🛰️ SWIR Satellite Image Super-Resolution

A modular, research-grade PyTorch project for enhancing the spatial resolution
of **Short-Wave Infrared (SWIR)** satellite imagery using deep learning.

---

## 📖 Project Overview

Satellite SWIR bands typically have lower spatial resolution than visible bands.
This project provides a clean training pipeline that can super-resolve single-band
SWIR imagery by a configurable scale factor (e.g., ×4) using:

| Model | Description |
|-------|-------------|
| **SRCNN** | Super-Resolution CNN — fast, lightweight baseline (✅ trained) |
| **U-Net** | Encoder-decoder with skip connections — stronger context |
| **USRCN** | U-Net variant with self-attention |
| **ESRGAN** | Enhanced SRGAN with RRDB blocks — perceptual quality |
| **SwinIR** | Swin Transformer hybrid — state-of-the-art |

**Key capabilities:**
- Patch-based training on INSAT-3DR HDF5 / GeoTIFF imagery
- PSNR & SSIM evaluation
- TensorBoard training curves
- Side-by-side LR / SR / HR visualisation
- AMP (fp16) training for GPU efficiency
- Perceptual (VGG16) loss for sharpness
- GAN-based adversarial training (ESRGAN / RaGAN)
- Multi-band SWIR support
- Weights & Biases experiment tracking
- Fully config-file driven — no source code changes needed to switch models

---

## 📂 Project Structure

```
project isro/
│
├── configs/
│   └── config.yaml            # Central config (paths, training, model)
│
├── data/
│   ├── raw/                   # Raw GeoTIFF SWIR files → git-ignored
│   ├── processed/             # Preprocessed NumPy arrays → git-ignored
│   └── patches/               # HDF5 HR/LR patch pairs → git-ignored
│
├── src/
│   ├── data/
│   │   ├── preprocess.py      # Load & normalise GeoTIFFs
│   │   ├── patch_generator.py # Extract & save HR/LR patch pairs
│   │   └── dataset.py         # PyTorch Dataset + DataLoader factory
│   │
│   ├── models/
│   │   ├── srcnn.py           # SRCNN architecture
│   │   ├── unet.py            # U-Net architecture
│   │   └── __init__.py        # Model registry + build_model()
│   │
│   ├── training/
│   │   ├── trainer.py         # Training loop (Trainer class)
│   │   └── losses.py          # Loss functions + build_loss()
│   │
│   ├── evaluation/
│   │   └── metrics.py         # PSNR, SSIM, full evaluate()
│   │
│   ├── visualization/
│   │   └── plot_results.py    # Comparison plots + training curves
│   │
│   └── utils/
│       ├── config_loader.py   # OmegaConf YAML loader
│       ├── logger.py          # Consistent logging setup
│       ├── seed.py            # Reproducibility seed setter
│       └── checkpoint.py      # Save / load model checkpoints
│
├── outputs/
│   ├── checkpoints/           # Saved .pth files
│   ├── logs/                  # Training logs + TensorBoard events
│   └── results/               # Saved comparison figures
│
├── tests/
│   ├── test_metrics.py        # PSNR & SSIM unit tests
│   ├── test_models.py         # Model forward-pass smoke tests
│   └── test_patch_generator.py # Patch extraction unit tests
│
├── notebooks/                 # Exploratory Jupyter notebooks
├── train.py                   # ✅ Main training entry point
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Setup Instructions

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd "project isro"
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify GPU availability (optional but recommended)

```python
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 🗂️ Data Preparation

### Step 1 — Place raw SWIR imagery

Copy your `.tif` GeoTIFF files into `data/raw/`.

### Step 2 — Preprocess

```bash
python -m src.data.preprocess --config configs/config.yaml
```

> Normalises each GeoTIFF and saves `.npy` files to `data/processed/`.

### Step 3 — Generate patches

```bash
# Generate training patches
python -m src.data.patch_generator --config configs/config.yaml --split train

# Generate validation patches
python -m src.data.patch_generator --config configs/config.yaml --split val
```

> Creates `data/patches/train.h5` and `data/patches/val.h5`.

---

## 🚀 How to Run Training

### Basic training (uses config defaults)

```bash
python train.py
```

### Specify a custom config

```bash
python train.py --config configs/config.yaml
```

### Switch to U-Net

Edit `configs/config.yaml`:
```yaml
model:
  name: "unet"
```

Then run:
```bash
python train.py
```

### Resume from a checkpoint

```bash
python train.py --resume outputs/checkpoints/best.pth
```

### Monitor with TensorBoard

```bash
tensorboard --logdir outputs/logs
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## ⚡ Key Configuration Options (`configs/config.yaml`)

| Key | Default | Description |
|-----|---------|-------------|
| `model.name` | `srcnn` | `srcnn` or `unet` |
| `data.patch_size` | `64` | HR patch size in pixels |
| `data.scale_factor` | `4` | Upscaling factor |
| `training.epochs` | `100` | Total training epochs |
| `training.batch_size` | `16` | Batch size |
| `training.learning_rate` | `1e-4` | Initial learning rate |
| `training.loss` | `mse` | `mse`, `l1` |
| `training.amp` | `true` | Mixed precision training |

---

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **PSNR** | Peak Signal-to-Noise Ratio (higher = better, measured in dB) |
| **SSIM** | Structural Similarity Index (range [0, 1], higher = better) |

---

## 🛣️ Roadmap

- [x] Full SRCNN training validation — **PSNR 35.53 dB ✅**
- [ ] Full U-Net training validation *(in progress)*
- [x] Perceptual loss integration — `src/training/perceptual_loss.py` ✅
- [x] ESRGAN model — `src/models/esrgan.py` ✅
- [x] SwinIR model — `src/models/swinir.py` ✅
- [x] GAN-based SR training — `src/training/gan_trainer.py` + `train_gan.py` ✅
- [x] Multi-band SWIR support — `src/data/multiband_dataset.py` ✅
- [x] Inference / prediction script — `predict.py` ✅
- [x] Weights & Biases integration — `src/utils/wandb_logger.py` ✅

### 🚀 GAN Training

```bash
# Warm-start generator for 5 epochs with pixel loss, then switch to adversarial
python train_gan.py --pretrain-epochs 5
```

### 📡 Multi-band SWIR

```bash
# Generate multi-band patches (bands 0 and 1)
python -c "
from src.data.multiband_dataset import build_multiband_hdf5
from pathlib import Path
build_multiband_hdf5(Path('data/processed'), Path('data/patches'), 64, 32, 4, bands=[0,1])
"
```

### 📊 W&B Tracking

```bash
pip install wandb
wandb login
# Then set logging.use_wandb: true in configs/config.yaml
python train.py
```

---

## 📜 License

This project is developed for ISRO research purposes.
