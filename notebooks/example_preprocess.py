"""
notebooks/example_preprocess.py
================================
Purpose:
    Standalone example script — demonstrates the full preprocessing pipeline:

        1. Load a SWIR image using data_loader
        2. Print metadata
        3. Generate LR-HR pair (Wald's protocol, ×4)
        4. Simulate a second pair with sensor noise
        5. Compare both pairs side-by-side
        6. Run a mini batch-process on a folder

Usage:
    # With a real file:
    python notebooks/example_preprocess.py --file path/to/swir.nc

    # With a synthetic image (no file needed):
    python notebooks/example_preprocess.py --synthetic
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# ── Make sure the project root is on sys.path ──────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.data_loader import load_swir, print_metadata
from src.data.preprocess import (
    generate_lr_hr_pair,
    generate_multi_scale_pairs,
    batch_process,
    visualize_lr_hr_pair,
)
from src.utils.logger import get_logger

log = get_logger(__name__, level=logging.INFO)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_synthetic_image(size: int = 256) -> np.ndarray:
    """
    Generate a realistic-looking synthetic SWIR scene using smooth gradients
    and a few bright 'hot' regions (representing emissive surfaces in SWIR).
    """
    rng = np.random.default_rng(42)

    # Smooth background gradient
    x = np.linspace(0, 1, size, dtype=np.float32)
    y = np.linspace(0, 1, size, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    base  = 0.3 * X + 0.2 * Y + 0.05 * rng.standard_normal((size, size))

    # Emissive 'hot spot' regions (bright patches)
    for _ in range(3):
        cx = rng.integers(30, size - 30)
        cy = rng.integers(30, size - 30)
        rx, ry = rng.integers(10, 40), rng.integers(10, 40)
        brightness = rng.uniform(0.6, 0.95)
        rr, cc = np.ogrid[:size, :size]
        mask = ((rr - cy) / ry) ** 2 + ((cc - cx) / rx) ** 2 <= 1
        base[mask] = np.clip(base[mask] + brightness, 0, 1)

    return np.clip(base.astype(np.float32), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

def run_demo(image: np.ndarray, stem: str = "synthetic") -> None:
    """Run the full preprocessing demo on a given image array."""

    log.info("=" * 60)
    log.info("Image shape : %s", image.shape)
    log.info("Value range : [%.4f, %.4f]", image.min(), image.max())
    log.info("=" * 60)

    # ── 1. Clean pair (bicubic down / nearest up, ×4) ─────────────────────
    log.info("[1/4] Generating clean LR-HR pair (×4, no noise) ...")
    pair_clean = generate_lr_hr_pair(
        image,
        scale_factor=4,
        down_method="bicubic",
        up_method="nearest",
        noise_type=None,
    )
    log.info(
        "    HR shape     : %s", pair_clean["hr"].shape
    )
    log.info(
        "    LR_small shape: %s  (×4 smaller)", pair_clean["lr_small"].shape
    )
    log.info(
        "    LR_up shape  : %s  (same as HR)", pair_clean["lr"].shape
    )

    visualize_lr_hr_pair(
        pair_clean,
        title_prefix=f"{stem} — Clean ×4",
        # Uncomment to save instead of display:
        # save_path=f"outputs/results/{stem}_clean_x4.png",
    )

    # ── 2. Noisy pair (Gaussian noise on LR, ×4) ─────────────────────────
    log.info("[2/4] Generating noisy LR-HR pair (×4, Gaussian noise) ...")
    pair_noisy = generate_lr_hr_pair(
        image,
        scale_factor=4,
        down_method="bicubic",
        up_method="nearest",
        noise_type="gaussian",
        noise_std=0.02,
        noise_seed=42,
    )

    visualize_lr_hr_pair(
        pair_noisy,
        title_prefix=f"{stem} — Gaussian Noise ×4",
        # save_path=f"outputs/results/{stem}_noisy_x4.png",
    )

    # ── 3. Multi-scale pairs (×2 and ×4 together) ─────────────────────────
    log.info("[3/4] Generating multi-scale pairs (×2 and ×4) ...")
    multi = generate_multi_scale_pairs(image, scales=(2, 4))
    for scale, pair in multi.items():
        log.info(
            "    ×%d → LR_small: %s | LR_up: %s | HR: %s",
            scale, pair["lr_small"].shape, pair["lr"].shape, pair["hr"].shape,
        )

    # ── 4. Batch processing demo ──────────────────────────────────────────
    log.info("[4/4] Batch processing demo (synthetic tmp folder) ...")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path   = Path(tmp)
        inp_dir    = tmp_path / "processed"
        out_dir    = tmp_path / "lr_hr_pairs"
        inp_dir.mkdir()

        # Write 3 synthetic images
        for i in range(3):
            img = make_synthetic_image(size=128)
            np.save(inp_dir / f"scene_{i:02d}.npy", img)

        processed = batch_process(
            input_dir=inp_dir,
            output_dir=out_dir,
            scale_factor=4,
            down_method="bicubic",
            up_method="nearest",
            noise_type="sensor",
            noise_std=0.01,
        )

        log.info("    Processed %d images.", len(processed))
        log.info("    Output files in: %s", out_dir)

        for key in ("hr", "lr", "lr_small"):
            files = list((out_dir / key).glob("*.npy"))
            log.info("      %s/: %d files", key, len(files))

    log.info("Demo complete ✓")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocessing pipeline demo.")
    parser.add_argument(
        "--file", type=str, default=None,
        help="Path to a real SWIR file (.nc / .h5 / .tif).",
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Use a synthetic image instead of a real file.",
    )
    args = parser.parse_args()

    if args.file:
        # ── Load real file ─────────────────────────────────────────────
        log.info("Loading file: %s", args.file)
        print_metadata(args.file)
        image = load_swir(args.file, normalize=True)
        run_demo(image, stem=Path(args.file).stem)

    elif args.synthetic or len(sys.argv) == 1:
        # ── Synthetic fallback (no file needed) ───────────────────────
        log.info("Using synthetic SWIR-like image (256×256) ...")
        image = make_synthetic_image(size=256)
        run_demo(image, stem="synthetic")

    else:
        parser.print_help()
        sys.exit(1)
