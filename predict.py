"""
predict.py — Inference script for SWIR Super-Resolution
=========================================================
Runs a trained model on new SWIR data and saves super-resolved outputs.

Usage examples:
    # Predict on a processed .npy file using best SRCNN checkpoint
    python predict.py --input data/processed/3RIMG_04APR2026_0515_L1C_SGP_V01R00_B2.npy

    # Predict using a specific checkpoint and model
    python predict.py --input data/processed/3RIMG_04APR2026_0515_L1C_SGP_V01R00_B2.npy \\
                      --checkpoint outputs/checkpoints/best.pth \\
                      --model unet

    # Predict on raw HDF5 INSAT-3DR file (auto-preprocesses)
    python predict.py --input data/raw/3RIMG_04APR2026_0515_L1C_SGP_V01R00_B2.h5

    # Predict on all .npy files in a folder
    python predict.py --input data/processed/ --batch
"""

import argparse
import logging
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import matplotlib.pyplot as plt

from src.models import build_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config_loader import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SWIR super-resolution inference on a satellite image.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Path to a .npy (preprocessed) or .h5 (raw INSAT-3DR) file, or a folder of .npy files.",
    )
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        default="outputs/checkpoints/best.pth",
        help="Path to the trained model checkpoint (.pth).",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Model architecture to use (srcnn | unet | usrcn). Defaults to config value.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="outputs/predictions",
        help="Directory where super-resolved outputs are saved.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=None,
        help="Override patch size for sliding-window inference. Defaults to config value.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=16,
        help="Overlap in pixels between adjacent patches during inference.",
    )
    parser.add_argument(
        "--no-save-npy",
        action="store_true",
        help="Skip saving the raw SR output as .npy.",
    )
    parser.add_argument(
        "--no-save-png",
        action="store_true",
        help="Skip saving the comparison PNG visualisation.",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="If --input is a folder, process all .npy files inside it.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_npy(path: Path) -> np.ndarray:
    """Load a preprocessed .npy image (H, W) float32 in [0, 1]."""
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array from .npy, got shape {arr.shape}")
    return arr


def load_h5_insat(path: Path) -> np.ndarray:
    """
    Load SWIR data from a raw INSAT-3DR HDF5 file (.h5).
    Normalises the raw digital number (DN) values to [0, 1] using
    the dataset's own min/max (robust percentile clipping at 2%/98%).
    """
    with h5py.File(path, "r") as f:
        # INSAT-3DR B2 band key — adjust if your HDF5 uses a different key
        keys = list(f.keys())
        data_key = None
        for candidate in ["IMG_SWIR", "SWIR", "data", keys[0]]:
            if candidate in keys:
                data_key = candidate
                break
        if data_key is None:
            raise KeyError(f"Could not detect SWIR band key in {path}. Found keys: {keys}")

        arr = f[data_key][()].astype(np.float32)

    if arr.ndim == 3:
        arr = arr[0]  # take first band if stacked

    # Robust normalisation
    p2, p98 = np.percentile(arr, [2, 98])
    arr = np.clip(arr, p2, p98)
    arr = (arr - p2) / (p98 - p2 + 1e-8)
    return arr.astype(np.float32)


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def sliding_window_inference(
    model: torch.nn.Module,
    image: np.ndarray,
    patch_size: int,
    scale_factor: int,
    overlap: int,
    device: torch.device,
) -> np.ndarray:
    """
    Run super-resolution on a full image using a sliding-window strategy.

    The image is divided into overlapping patches of `patch_size × patch_size`.
    Each patch is upscaled by `scale_factor`. The results are blended in the
    overlap regions using a linear (tent) weight window to avoid seam artefacts.

    Args:
        model:        Loaded SR model in eval mode.
        image:        Input image as float32 ndarray (H, W) in [0, 1].
        patch_size:   LR patch size in pixels.
        scale_factor: Upscaling factor applied by the model.
        overlap:      Overlap between adjacent LR patches (pixels).
        device:       Torch device.

    Returns:
        Super-resolved image as float32 ndarray (H*scale, W*scale) in [0, 1].
    """
    H, W = image.shape
    stride = patch_size - overlap
    out_H = H * scale_factor
    out_W = W * scale_factor
    out_patch = patch_size * scale_factor

    # Accumulators for blending
    output_acc = np.zeros((out_H, out_W), dtype=np.float64)
    weight_acc = np.zeros((out_H, out_W), dtype=np.float64)

    # 1-D tent (triangular) window → separable 2-D blend weight
    def _tent(n: int) -> np.ndarray:
        w = np.ones(n, dtype=np.float64)
        ramp = min(overlap, n // 2)
        if ramp > 0:
            w[:ramp] = np.linspace(0.1, 1.0, ramp)
            w[-ramp:] = np.linspace(1.0, 0.1, ramp)
        return w

    wH = _tent(out_patch)
    wW = _tent(out_patch)
    weight_2d = np.outer(wH, wW)

    model.eval()
    with torch.no_grad():
        # Iterate over LR patch grid
        y_starts = list(range(0, H - patch_size + 1, stride))
        if not y_starts or y_starts[-1] + patch_size < H:
            y_starts.append(max(0, H - patch_size))

        x_starts = list(range(0, W - patch_size + 1, stride))
        if not x_starts or x_starts[-1] + patch_size < W:
            x_starts.append(max(0, W - patch_size))

        total = len(y_starts) * len(x_starts)
        processed = 0

        for y in y_starts:
            for x in x_starts:
                patch = image[y:y + patch_size, x:x + patch_size]
                tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)

                sr_patch = model(tensor)
                sr_np = sr_patch.squeeze().cpu().numpy()  # (H*s, W*s)
                sr_np = np.clip(sr_np, 0.0, 1.0)

                # Map back to output coordinates
                oy = y * scale_factor
                ox = x * scale_factor
                oh, ow = sr_np.shape

                # Crop weight if patch is at boundary
                w = weight_2d[:oh, :ow]
                output_acc[oy:oy + oh, ox:ox + ow] += sr_np * w
                weight_acc[oy:oy + oh, ox:ox + ow] += w

                processed += 1
                if processed % 50 == 0 or processed == total:
                    print(f"  Sliding window: {processed}/{total} patches", end="\r", flush=True)

    print()  # newline after progress
    # Normalise by accumulated weights (avoid division by zero)
    weight_acc = np.where(weight_acc == 0, 1.0, weight_acc)
    result = (output_acc / weight_acc).astype(np.float32)
    return result


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def save_comparison_png(
    lr_image: np.ndarray,
    sr_image: np.ndarray,
    save_path: Path,
    stem: str,
) -> None:
    """Save a side-by-side LR | SR comparison as a PNG figure."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"SWIR Super-Resolution — {stem}", fontsize=13, fontweight="bold")

    axes[0].imshow(lr_image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title(f"Low Resolution  ({lr_image.shape[1]}×{lr_image.shape[0]})", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(sr_image, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
    axes[1].set_title(f"Super Resolution  ({sr_image.shape[1]}×{sr_image.shape[0]})", fontsize=10)
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Core prediction function
# ---------------------------------------------------------------------------

def predict_single(
    image: np.ndarray,
    stem: str,
    model: torch.nn.Module,
    cfg,
    output_dir: Path,
    patch_size: int,
    overlap: int,
    device: torch.device,
    save_npy: bool,
    save_png: bool,
    log,
) -> None:
    """Run SR on a single image and save results."""
    scale_factor = cfg.data.scale_factor
    H, W = image.shape
    log.info("Input image: %s  shape=(%d, %d)", stem, H, W)

    t0 = time.perf_counter()
    sr_image = sliding_window_inference(
        model=model,
        image=image,
        patch_size=patch_size,
        scale_factor=scale_factor,
        overlap=overlap,
        device=device,
    )
    elapsed = time.perf_counter() - t0
    log.info("Inference done in %.2f s → SR shape: %s", elapsed, sr_image.shape)

    output_dir.mkdir(parents=True, exist_ok=True)

    if save_npy:
        npy_path = output_dir / f"{stem}_sr.npy"
        np.save(npy_path, sr_image)
        log.info("Saved SR array → %s", npy_path)

    if save_png:
        png_path = output_dir / f"{stem}_comparison.png"
        save_comparison_png(image, sr_image, png_path, stem)
        log.info("Saved comparison PNG → %s", png_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    log = get_logger(__name__, log_file=Path(cfg.paths.log_dir) / "predict.log")

    set_seed(cfg.training.seed)

    # ── Device ──────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Running on device: %s", device)

    # ── Model ───────────────────────────────────────────────────────────────
    model_name = args.model or cfg.model.name
    log.info("Loading model: %s", model_name)
    model = build_model(model_name, cfg).to(device)

    # ── Checkpoint ──────────────────────────────────────────────────────────
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        log.info("Loading checkpoint: %s", ckpt_path)
        load_checkpoint(ckpt_path, model, device=device)
    else:
        log.warning(
            "Checkpoint not found at %s — running with random (untrained) weights!", ckpt_path
        )

    model.eval()

    # ── Patch size ──────────────────────────────────────────────────────────
    patch_size = args.patch_size or cfg.data.patch_size
    overlap = args.overlap
    output_dir = Path(args.output_dir)

    # ── Collect input files ─────────────────────────────────────────────────
    input_path = Path(args.input)
    if args.batch and input_path.is_dir():
        files = sorted(input_path.glob("*.npy"))
        if not files:
            log.error("No .npy files found in %s", input_path)
            return
        log.info("Batch mode: %d files found in %s", len(files), input_path)
    elif input_path.is_file():
        files = [input_path]
    else:
        log.error("Input path does not exist or is not a file/folder: %s", input_path)
        return

    # ── Run inference ────────────────────────────────────────────────────────
    for file_path in files:
        log.info("Processing: %s", file_path.name)
        suffix = file_path.suffix.lower()

        if suffix == ".npy":
            image = load_npy(file_path)
        elif suffix in (".h5", ".hdf5"):
            log.info("Raw HDF5 detected — applying normalisation.")
            image = load_h5_insat(file_path)
        else:
            log.warning("Unsupported file format: %s — skipping.", suffix)
            continue

        predict_single(
            image=image,
            stem=file_path.stem,
            model=model,
            cfg=cfg,
            output_dir=output_dir,
            patch_size=patch_size,
            overlap=overlap,
            device=device,
            save_npy=not args.no_save_npy,
            save_png=not args.no_save_png,
            log=log,
        )

    log.info("All predictions complete. Results saved to: %s", output_dir)
    print(f"\n✅ Done! Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
