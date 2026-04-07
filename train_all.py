"""
train_all.py — Sequential trainer for SRCNN, UNet, and USRCN
=============================================================
Trains all three super-resolution models one after the other,
saves each to its own checkpoint sub-directory, and then runs
sliding-window inference on every raw .h5 image found in data/raw/.

Directory layout after running this script
-------------------------------------------
outputs/
    checkpoints/
        srcnn/
            best.pth
            latest.pth
        unet/
            best.pth
            latest.pth
        usrcn/
            best.pth
            latest.pth
    predictions/
        srcnn/
            <stem>_sr.npy
            <stem>_comparison.png
        unet/  ...
        usrcn/ ...
    logs/
        train_all.log
    results/
        all_models_metrics.json

Usage
-----
    python train_all.py                        # defaults: 5 epochs, all 3 models
    python train_all.py --epochs 20            # override epoch count
    python train_all.py --models srcnn unet    # train subset only
    python train_all.py --skip-train           # prediction only (needs saved ckpts)
    python train_all.py --skip-predict         # training only
    python train_all.py --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional

import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

from src.data.dataset import get_dataloader
from src.models import build_model
from src.training.engine import train_one_epoch, validate
from src.training.loss import build_loss
from src.utils.checkpoint import save_checkpoint, load_checkpoint
from src.utils.config_loader import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
CHECKPOINT_ROOT = BASE_DIR / "outputs" / "checkpoints"
PREDICTION_ROOT = BASE_DIR / "outputs" / "predictions"
LOG_DIR         = BASE_DIR / "outputs" / "logs"
RESULTS_DIR     = BASE_DIR / "outputs" / "results"
PATCH_DIR       = BASE_DIR / "data" / "patches"
RAW_DIR         = BASE_DIR / "data" / "raw"

MODELS = ["srcnn", "unet", "usrcn"]

# ── Banner helpers ────────────────────────────────────────────────────────────

def _banner(text: str, width: int = 70, char: str = "=") -> str:
    border = char * width
    pad    = (width - len(text) - 2) // 2
    return f"\n{border}\n{' ' * pad} {text}\n{border}"


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SRCNN, UNet, and USRCN sequentially, then predict.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        default="configs/config.yaml",
        help="Base YAML config file.",
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=None,
        help="Override the number of training epochs (applies to all models).",
    )
    parser.add_argument(
        "--models", "-m",
        nargs="+",
        choices=MODELS,
        default=MODELS,
        help="Which models to train/predict (space-separated).",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training; go straight to prediction using existing checkpoints.",
    )
    parser.add_argument(
        "--skip-predict",
        action="store_true",
        help="Skip prediction after training.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=None,
        help="Override patch size for sliding-window inference.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=16,
        help="Overlap between adjacent patches during inference (pixels).",
    )
    parser.add_argument(
        "--predict-input",
        type=str,
        default=None,
        help=(
            "Path to a single .h5 / .npy file or folder of .npy files for "
            "prediction.  Defaults to all .h5 files in data/raw/."
        ),
    )
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
#  Config helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _make_model_cfg(base_cfg, model_name: str, epochs: Optional[int] = None):
    """
    Return a deep-copied config with:
      - model.name set to *model_name*
      - training block merged with model_training.<model_name> overrides
      - checkpoint/log/results dirs pointing to the right sub-folders

    Priority (highest first):
      CLI --epochs arg  >  model_training.<name>  >  global training defaults
    """
    cfg = OmegaConf.to_container(base_cfg, resolve=True)   # plain dict

    # Apply per-model training overrides if present
    model_overrides = cfg.get("model_training", {}).get(model_name, {})
    if model_overrides:
        cfg["training"].update(model_overrides)

    cfg["model"]["name"] = model_name

    # CLI epoch count takes highest priority
    if epochs is not None:
        cfg["training"]["epochs"] = epochs

    # Point checkpoint dir to the model-specific sub-folder
    cfg["paths"]["checkpoint_dir"] = str(CHECKPOINT_ROOT / model_name)
    cfg["paths"]["log_dir"]        = str(LOG_DIR)
    cfg["paths"]["results_dir"]    = str(RESULTS_DIR)
    return OmegaConf.create(cfg)


# ═══════════════════════════════════════════════════════════════════════════════
#  Optimiser / Scheduler builders  (mirrors train.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_optimizer(model: torch.nn.Module, cfg) -> torch.optim.Optimizer:
    return torch.optim.Adam(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )


def _build_scheduler(optimizer: torch.optim.Optimizer, cfg):
    name = cfg.training.scheduler.lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.training.epochs
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=cfg.training.lr_step_size,
            gamma=cfg.training.lr_gamma,
        )
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")
    return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Training loop for a single model
# ═══════════════════════════════════════════════════════════════════════════════

def train_model(
    model_name: str,
    base_cfg,
    device: torch.device,
    log: logging.Logger,
    epochs_override: Optional[int] = None,
) -> Dict[str, float]:
    """
    Train *model_name* and save checkpoints to
    outputs/checkpoints/<model_name>/.

    Returns
    -------
    dict with keys 'best_psnr', 'best_ssim'.
    """
    cfg = _make_model_cfg(base_cfg, model_name, epochs=epochs_override)

    log.info(_banner(f"TRAINING  {model_name.upper()}"))
    log.info("Epochs : %d", cfg.training.epochs)
    log.info("Device : %s", device)

    set_seed(cfg.training.seed)

    # ── Model ────────────────────────────────────────────────────────────────
    model = build_model(model_name, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Model: %s | Params: %s", model_name, f"{n_params:,}")

    # ── Optimiser / Scheduler / Loss ─────────────────────────────────────────
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)
    criterion = build_loss(cfg)

    use_amp = getattr(cfg.training, "amp", False) and device.type == "cuda"
    scaler  = torch.amp.GradScaler("cuda") if use_amp else None
    throttle = float(getattr(cfg.training, "gpu_throttle", 0.0))
    log.info(
        "AMP: %s | Batch: %d | LR: %.2e | WD: %.2e | Clip: %.1f | "
        "GPU throttle: %.0f ms/batch",
        "ON" if use_amp else "OFF",
        cfg.training.batch_size,
        cfg.training.learning_rate,
        cfg.training.weight_decay,
        cfg.training.gradient_clip,
        throttle * 1000,
    )

    # ── DataLoaders ──────────────────────────────────────────────────────────
    train_loader = get_dataloader(
        h5_path     = PATCH_DIR / "train.h5",
        batch_size  = cfg.training.batch_size,
        shuffle     = True,
        num_workers = cfg.data.num_workers,
        pin_memory  = cfg.data.pin_memory,
    )
    val_loader = get_dataloader(
        h5_path     = PATCH_DIR / "val.h5",
        batch_size  = cfg.training.batch_size,
        shuffle     = False,
        num_workers = cfg.data.num_workers,
        pin_memory  = cfg.data.pin_memory,
    )

    # ── Output directories ───────────────────────────────────────────────────
    ckpt_dir = CHECKPOINT_ROOT / model_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Training loop ────────────────────────────────────────────────────────
    best_psnr = -1.0
    best_ssim =  0.0
    grad_clip = cfg.training.gradient_clip

    for epoch in range(1, cfg.training.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(
            model           = model,
            dataloader      = train_loader,
            optimizer       = optimizer,
            loss_fn         = criterion,
            device          = device,
            scaler          = scaler,
            gradient_clip   = grad_clip,
            sleep_per_batch = throttle,
        )

        if scheduler is not None:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        else:
            current_lr = optimizer.param_groups[0]["lr"]

        val_metrics = validate(
            model      = model,
            dataloader = val_loader,
            loss_fn    = criterion,
            device     = device,
        )
        val_psnr = val_metrics["psnr"]
        val_ssim = val_metrics["ssim"]
        elapsed  = time.perf_counter() - t0

        log.info(
            "[%s] Epoch %d/%d | Train Loss: %.4f | Val PSNR: %.2f dB | "
            "Val SSIM: %.4f | LR: %.6f | %.1fs",
            model_name.upper(), epoch, cfg.training.epochs,
            train_loss, val_psnr, val_ssim, current_lr, elapsed,
        )

        # Always save the latest checkpoint
        save_checkpoint(
            model          = model,
            optimizer      = optimizer,
            epoch          = epoch,
            metric         = val_psnr,
            checkpoint_dir = ckpt_dir,
            filename       = "latest.pth",
        )

        # Save best checkpoint when PSNR improves
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            best_ssim = val_ssim
            save_checkpoint(
                model          = model,
                optimizer      = optimizer,
                epoch          = epoch,
                metric         = val_psnr,
                checkpoint_dir = ckpt_dir,
                filename       = "best.pth",
            )
            log.info("  ✅ New best PSNR: %.2f dB → saved best.pth", best_psnr)

    log.info(
        _banner(f"{model_name.upper()} DONE  |  Best PSNR: {best_psnr:.2f} dB")
    )
    return {"best_psnr": best_psnr, "best_ssim": best_ssim}


# ═══════════════════════════════════════════════════════════════════════════════
#  Inference helpers  (mirrors predict.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _load_h5_insat(path: Path) -> np.ndarray:
    """Load + normalize an INSAT-3DR SWIR HDF5 file to [0, 1]."""
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        data_key = None
        for candidate in ["IMG_SWIR", "SWIR", "data", keys[0]]:
            if candidate in keys:
                data_key = candidate
                break
        if data_key is None:
            raise KeyError(f"Cannot find SWIR key in {path}. Keys: {keys}")
        arr = f[data_key][()].astype(np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    p2, p98 = np.percentile(arr, [2, 98])
    arr = np.clip(arr, p2, p98)
    arr = (arr - p2) / (p98 - p2 + 1e-8)
    return arr.astype(np.float32)


def _load_npy(path: Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array, got shape {arr.shape}")
    return arr


def _tent_weight(n: int, overlap: int) -> np.ndarray:
    """Smooth tent (Hann-window) blending weights.

    Uses a raised-cosine (Hann) ramp on the overlap zones so patch
    boundaries blend continuously — avoids the dark-dot grid artifact
    that appears with hard-edged or linear ramps starting near zero.
    """
    w    = np.ones(n, dtype=np.float64)
    ramp = min(overlap, n // 2)
    if ramp > 0:
        # Hann window: smoothly goes 0→1 on leading edge, 1→0 on trailing edge
        hann = np.hanning(ramp * 2)          # full symmetric window
        w[:ramp]  = hann[:ramp]              # rising half
        w[-ramp:] = hann[ramp:]              # falling half
        # Floor at 0.5 so even corners still contribute meaningfully
        w = np.clip(w, 0.5, 1.0)
    return w


def _needs_bicubic_upsample(model: torch.nn.Module) -> bool:
    """Return True if the model expects a bicubic-upsampled LR input.

    All current models (SRCNN, UNet, USRCN) are refinement networks:
    they receive a bicubic-upsampled LR image (same H×W as the HR target)
    and output an SR image of the same spatial size.  None of them contain
    an internal LR→HR upsampling stage.

    If you add a model that does its own upsampling (e.g. a pixel-shuffle
    end-to-end model), add its class name to the exclusion set below.
    """
    cls = type(model).__name__.lower()
    # Models that do their OWN upsampling — feed raw LR patches directly
    self_upsampling_models: set[str] = set()   # e.g. {"esrgan", "swinir"}
    return cls not in self_upsampling_models


def sliding_window_inference(
    model:        torch.nn.Module,
    image:        np.ndarray,
    patch_size:   int,
    scale_factor: int,
    overlap:      int,
    device:       torch.device,
) -> np.ndarray:
    """Sliding-window super-resolution with tent-weight blending.

    For SRCNN-style models (refinement networks) the LR patch is first
    bicubic-upsampled to HR size before being fed to the model, matching
    how they were trained.  Models with internal upsamplers (UNet, USRCN)
    receive the raw LR patch directly.
    """
    H, W   = image.shape
    stride = patch_size - overlap
    out_H  = H * scale_factor
    out_W  = W * scale_factor
    out_p  = patch_size * scale_factor

    # Determine whether this model needs pre-upsampled input
    bicubic_input = _needs_bicubic_upsample(model)

    acc  = np.zeros((out_H, out_W), dtype=np.float64)
    wacc = np.zeros((out_H, out_W), dtype=np.float64)
    w2d  = np.outer(_tent_weight(out_p, overlap * scale_factor),
                    _tent_weight(out_p, overlap * scale_factor))

    y_starts = list(range(0, H - patch_size + 1, stride))
    if not y_starts or y_starts[-1] + patch_size < H:
        y_starts.append(max(0, H - patch_size))
    x_starts = list(range(0, W - patch_size + 1, stride))
    if not x_starts or x_starts[-1] + patch_size < W:
        x_starts.append(max(0, W - patch_size))

    total     = len(y_starts) * len(x_starts)
    processed = 0

    model.eval()
    with torch.no_grad():
        for y in y_starts:
            for x in x_starts:
                patch  = image[y : y + patch_size, x : x + patch_size]
                tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)

                if bicubic_input:
                    # SRCNN: upsample LR patch to HR size first
                    tensor = torch.nn.functional.interpolate(
                        tensor,
                        size=(out_p, out_p),
                        mode="bicubic",
                        align_corners=False,
                    )

                sr_np  = model(tensor).squeeze().cpu().numpy()
                sr_np  = np.clip(sr_np, 0.0, 1.0)

                oy, ox = y * scale_factor, x * scale_factor
                oh, ow = sr_np.shape
                w      = w2d[:oh, :ow]
                acc [oy:oy+oh, ox:ox+ow] += sr_np * w
                wacc[oy:oy+oh, ox:ox+ow] += w

                processed += 1
                if processed % 50 == 0 or processed == total:
                    print(f"  Patches: {processed}/{total}", end="\r", flush=True)

    print()
    wacc = np.where(wacc == 0, 1.0, wacc)
    return (acc / wacc).astype(np.float32)


def _save_comparison_png(
    lr:   np.ndarray,
    sr:   np.ndarray,
    path: Path,
    stem: str,
    model_name: str,
) -> None:
    """Save a 3-panel (LR | SR | difference) comparison figure."""
    diff = np.abs(lr_up := np.clip(
        np.kron(lr, np.ones((sr.shape[0]//lr.shape[0],
                             sr.shape[1]//lr.shape[1]), dtype=np.float32)),
        0, 1,
    ) - sr)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        f"SWIR Super-Resolution [{model_name.upper()}] — {stem}",
        fontsize=13, fontweight="bold",
    )

    axes[0].imshow(lr,    cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title(f"Low Resolution  ({lr.shape[1]}×{lr.shape[0]})", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(sr,    cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
    axes[1].set_title(f"Super Resolution ({sr.shape[1]}×{sr.shape[0]})", fontsize=10)
    axes[1].axis("off")

    im = axes[2].imshow(diff, cmap="hot",  vmin=0, vmax=0.3)
    axes[2].set_title("Absolute Difference", fontsize=10)
    axes[2].axis("off")
    plt.colorbar(im, ax=axes[2], fraction=0.03)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
#  Prediction for a single model
# ═══════════════════════════════════════════════════════════════════════════════

def predict_model(
    model_name:   str,
    base_cfg,
    device:       torch.device,
    log:          logging.Logger,
    input_files:  List[Path],
    patch_size:   Optional[int] = None,
    overlap:      int           = 16,
) -> Dict[str, object]:
    """
    Load the best checkpoint for *model_name* and run sliding-window
    inference on every file in *input_files*.

    Outputs are saved to outputs/predictions/<model_name>/.

    Returns
    -------
    dict mapping stem → {'npy': path, 'png': path}.
    """
    log.info(_banner(f"PREDICTION  {model_name.upper()}"))

    cfg     = _make_model_cfg(base_cfg, model_name)
    ckpt    = CHECKPOINT_ROOT / model_name / "best.pth"

    if not ckpt.exists():
        log.error(
            "Checkpoint not found for %s at %s — skipping prediction.",
            model_name, ckpt,
        )
        return {}

    model = build_model(model_name, cfg).to(device)
    load_checkpoint(ckpt, model, device=device)
    model.eval()

    scale_factor = cfg.data.scale_factor
    ps           = patch_size or cfg.data.patch_size
    out_dir      = PREDICTION_ROOT / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, object] = {}

    for file_path in input_files:
        log.info("  ← Processing: %s", file_path.name)
        suffix = file_path.suffix.lower()

        try:
            if suffix == ".npy":
                image = _load_npy(file_path)
            elif suffix in (".h5", ".hdf5"):
                log.info("    Raw HDF5 detected — normalising…")
                image = _load_h5_insat(file_path)
            else:
                log.warning("    Unsupported format %s — skipping.", suffix)
                continue
        except Exception as exc:
            log.error("    Failed to load %s: %s", file_path.name, exc)
            continue

        stem = file_path.stem
        t0   = time.perf_counter()

        sr_image = sliding_window_inference(
            model        = model,
            image        = image,
            patch_size   = ps,
            scale_factor = scale_factor,
            overlap      = overlap,
            device       = device,
        )
        elapsed = time.perf_counter() - t0

        # Save .npy
        npy_path = out_dir / f"{stem}_sr.npy"
        np.save(npy_path, sr_image)

        # Save comparison PNG (requires a upsampled LR for the diff panel)
        png_path = out_dir / f"{stem}_comparison.png"
        _save_comparison_png(image, sr_image, png_path, stem, model_name)

        log.info(
            "  ✅ %s — SR shape %s | %.1fs → %s",
            stem, sr_image.shape, elapsed, out_dir,
        )
        results[stem] = {"npy": str(npy_path), "png": str(png_path)}

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  Main orchestrator
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    args = parse_args()

    # ── Logging ──────────────────────────────────────────────────────────────
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log = get_logger(__name__, log_file=LOG_DIR / "train_all.log")

    log.info(_banner("SWIR SUPER-RESOLUTION — FULL PIPELINE", char="★"))
    log.info("Models  : %s", args.models)
    log.info("Config  : %s", args.config)

    # ── Base config ──────────────────────────────────────────────────────────
    base_cfg = load_config(args.config)

    # ── Device & GPU performance flags ──────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device  : %s", device)

    if device.type == "cuda":
        # cudnn.benchmark: auto-select the fastest conv algorithm for fixed
        # input sizes — gives a measurable throughput boost after a short
        # warm-up period at the start of training.
        torch.backends.cudnn.benchmark = True
        # Allow TF32 on Ampere GPUs (RTX 30xx) for matmul and convolutions.
        # TF32 is ~3× faster than FP32 with minimal precision loss for SR.
        torch.backends.cuda.matmul.allow_tf32  = True
        torch.backends.cudnn.allow_tf32        = True
        # Non-deterministic algorithms are often faster; we already seed via set_seed.
        torch.backends.cudnn.deterministic     = False
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024**3
        log.info("GPU     : %s | VRAM: %.1f GB", gpu_name, vram_gb)
        log.info("Flags   : cudnn.benchmark=True  tf32=True  deterministic=False")
    else:
        log.warning("CUDA not available — training on CPU (very slow).")

    # ── Training phase ───────────────────────────────────────────────────────
    all_metrics: Dict[str, Dict[str, float]] = {}

    if not args.skip_train:
        log.info("\n▶ Starting training for %d model(s)…\n", len(args.models))

        for model_name in args.models:
            try:
                metrics = train_model(
                    model_name     = model_name,
                    base_cfg       = base_cfg,
                    device         = device,
                    log            = log,
                    epochs_override = args.epochs,
                )
                all_metrics[model_name.upper()] = metrics
            except Exception as exc:
                log.exception("Training failed for %s: %s", model_name, exc)
                all_metrics[model_name.upper()] = {"error": str(exc)}

        # Persist training summary
        metrics_path = RESULTS_DIR / "training_metrics.json"
        with open(metrics_path, "w") as fp:
            json.dump(all_metrics, fp, indent=4)
        log.info("\nTraining metrics saved → %s", metrics_path)
    else:
        log.info("⏭  Training skipped (--skip-train).")

    # ── Collect input files for prediction ───────────────────────────────────
    if not args.skip_predict:
        if args.predict_input:
            p = Path(args.predict_input)
            if p.is_dir():
                input_files = sorted(p.glob("*.npy"))
            elif p.is_file():
                input_files = [p]
            else:
                log.error("--predict-input path not found: %s", p)
                return
        else:
            # Default: all .h5 files in data/raw/
            input_files = sorted(RAW_DIR.glob("*.h5"))
            if not input_files:
                log.warning(
                    "No .h5 files found in %s. "
                    "Falling back to .npy files in data/processed/.",
                    RAW_DIR,
                )
                input_files = sorted(
                    (BASE_DIR / "data" / "processed").glob("*.npy")
                )

        if not input_files:
            log.error("No input files found for prediction — aborting predict phase.")
        else:
            log.info("\n▶ Running prediction on %d file(s)…", len(input_files))
            log.info("  Files: %s", [f.name for f in input_files])

            prediction_summary: Dict[str, object] = {}

            for model_name in args.models:
                try:
                    pred_results = predict_model(
                        model_name  = model_name,
                        base_cfg    = base_cfg,
                        device      = device,
                        log         = log,
                        input_files = input_files,
                        patch_size  = args.patch_size,
                        overlap     = args.overlap,
                    )
                    prediction_summary[model_name.upper()] = pred_results
                except Exception as exc:
                    log.exception("Prediction failed for %s: %s", model_name, exc)
                    prediction_summary[model_name.upper()] = {"error": str(exc)}

            # Save prediction manifest
            manifest_path = RESULTS_DIR / "prediction_manifest.json"
            with open(manifest_path, "w") as fp:
                json.dump(prediction_summary, fp, indent=4)
            log.info("\nPrediction manifest saved → %s", manifest_path)
    else:
        log.info("⏭  Prediction skipped (--skip-predict).")

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info(_banner("ALL DONE", char="★"))

    if all_metrics:
        log.info("\n📊 Training Results:")
        log.info("  %-10s  %-12s  %-12s", "Model", "Best PSNR", "Best SSIM")
        log.info("  " + "-" * 36)
        for name, m in all_metrics.items():
            if "error" in m:
                log.info("  %-10s  ERROR: %s", name, m["error"])
            else:
                log.info(
                    "  %-10s  %-12.2f  %-12.4f",
                    name, m.get("best_psnr", 0.0), m.get("best_ssim", 0.0),
                )

    print(f"\n✅ Pipeline complete!")
    if not args.skip_predict:
        print(f"   Predictions saved to: {PREDICTION_ROOT}")
    if not args.skip_train:
        print(f"   Checkpoints saved to: {CHECKPOINT_ROOT}")
        print(f"   Training metrics  to: {RESULTS_DIR / 'training_metrics.json'}")


if __name__ == "__main__":
    main()
