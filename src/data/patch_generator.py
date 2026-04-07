"""
src/data/patch_generator.py
-----------------------------
Purpose:
    Extract overlapping HR / LR patch pairs from processed SWIR images
    and store them as an HDF5 dataset for efficient data loading.

Workflow:
    HR image (full res) ──► extract HR patches
                        └──► downsample ──► LR patches
    Save pairs to patches/train.h5  (keys: 'hr', 'lr')

Usage:
    python -m src.data.patch_generator --config configs/config.yaml
"""

import logging
from pathlib import Path

import h5py         # type: ignore
import numpy as np
from tqdm import tqdm   # type: ignore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core patch extraction
# ---------------------------------------------------------------------------

def extract_patches(
    image: np.ndarray,
    patch_size: int,
    stride: int,
) -> np.ndarray:
    """
    Extract overlapping square patches from a 2-D image.

    Args:
        image:      2-D float32 array (H, W).
        patch_size: Side length of each patch (pixels).
        stride:     Step between consecutive patches.

    Returns:
        3-D array of shape (N, patch_size, patch_size) where N is the
        number of valid patches.
    """
    H, W = image.shape
    patches = []

    for r in range(0, H - patch_size + 1, stride):
        for c in range(0, W - patch_size + 1, stride):
            patch = image[r : r + patch_size, c : c + patch_size]
            patches.append(patch)

    if not patches:
        logger.warning(
            "No patches extracted — image (%d×%d) smaller than patch size (%d).",
            H, W, patch_size,
        )
        return np.empty((0, patch_size, patch_size), dtype=np.float32)

    return np.stack(patches, axis=0).astype(np.float32)


def downsample(hr_patch: np.ndarray, scale: int) -> np.ndarray:
    """
    Create a low-resolution patch by downsampling then upsampling
    (bicubic) to match the HR spatial dimensions.

    Args:
        hr_patch: Single HR patch of shape (patch_size, patch_size).
        scale:    Downscaling factor.

    Returns:
        LR patch of shape (patch_size, patch_size) — same size as HR.
    """
    # TODO: switch to cv2.resize for speed once cv2 is confirmed available
    from PIL import Image  # type: ignore

    h, w = hr_patch.shape
    lr_size = (w // scale, h // scale)

    pil = Image.fromarray(hr_patch)
    lr = pil.resize(lr_size, Image.BICUBIC)
    lr_up = lr.resize((w, h), Image.BICUBIC)
    return np.array(lr_up, dtype=np.float32)


# ---------------------------------------------------------------------------
# HDF5 dataset builder
# ---------------------------------------------------------------------------

def build_hdf5_dataset(
    processed_dir: Path,
    patch_dir: Path,
    patch_size: int,
    stride: int,
    scale: int,
    split: str = "train",
) -> None:
    """
    Scan `processed_dir` for .npy images, extract patch pairs, and write
    them to `patch_dir/<split>.h5`.

    Args:
        processed_dir: Directory with preprocessed .npy image files.
        patch_dir:     Output directory for HDF5 files.
        patch_size:    Patch side length (HR).
        stride:        Extraction stride.
        scale:         Downscaling factor for LR generation.
        split:         Dataset split label: 'train' | 'val' | 'test'.
    """
    patch_dir.mkdir(parents=True, exist_ok=True)
    npy_files = sorted(processed_dir.glob("*.npy"))

    if not npy_files:
        logger.error("No .npy files found in %s. Run preprocess.py first.", processed_dir)
        return

    out_path = patch_dir / f"{split}.h5"
    all_hr, all_lr = [], []

    for npy in tqdm(npy_files, desc=f"Building {split} patches"):
        image = np.load(npy)
        hr_patches = extract_patches(image, patch_size, stride)
        lr_patches = np.stack([downsample(p, scale) for p in hr_patches], axis=0)
        all_hr.append(hr_patches)
        all_lr.append(lr_patches)

    all_hr = np.concatenate(all_hr, axis=0)
    all_lr = np.concatenate(all_lr, axis=0)

    with h5py.File(out_path, "w") as f:
        f.create_dataset("hr", data=all_hr, compression="gzip")
        f.create_dataset("lr", data=all_lr, compression="gzip")

    logger.info(
        "Saved %d patch pairs → %s", len(all_hr), out_path
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from src.utils import load_config, get_logger

    parser = argparse.ArgumentParser(description="Generate HR/LR patch pairs.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    log = get_logger(__name__)

    build_hdf5_dataset(
        processed_dir=Path(cfg.paths.processed_dir),
        patch_dir=Path(cfg.paths.patch_dir),
        patch_size=cfg.data.patch_size,
        stride=cfg.data.stride,
        scale=cfg.data.scale_factor,
        split=args.split,
    )
