"""
src/data/multiband_dataset.py
------------------------------
Multi-band SWIR dataset support.

INSAT-3DR and similar satellites provide multiple infrared / SWIR bands.
This module extends the core SWIRDataset to handle:

    - Multi-channel HDF5 patch files (shape: N, bands, H, W)
    - Band selection / stacking
    - Per-band normalisation
    - Backward-compatible single-band fallback

HDF5 file format (multi-band):
    Dataset keys must be 'hr' and 'lr'.
    Shape: (N, C, H, W) where C = number of bands.

Usage:
    from src.data.multiband_dataset import Multiband SWIRDataset, get_multiband_dataloader

    dataset = MultibandSWIRDataset("data/patches/train_mb.h5", bands=[0, 1, 2])
    loader  = get_multiband_dataloader("data/patches/train_mb.h5", batch_size=8)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import h5py        # type: ignore
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Multi-band Dataset
# ---------------------------------------------------------------------------

class MultibandSWIRDataset(Dataset):
    """
    PyTorch Dataset for multi-band SWIR super-resolution.

    Reads HR / LR patch pairs from an HDF5 file that stores
    multi-channel imagery: shape ``(N, C, H, W)``.

    Args:
        h5_path:    Path to the .h5 patch file.
        bands:      List of band indices to load. ``None`` = all bands.
        transform:  Optional albumentations transform (applied per-sample).
        normalise:  If True, normalise each band to [0, 1] per-sample using
                    the band's min/max.  Disable if patches are already normalised.
    """

    def __init__(
        self,
        h5_path: str | Path,
        bands: Optional[List[int]] = None,
        transform: Optional[Callable] = None,
        normalise: bool = False,
    ) -> None:
        self.h5_path   = Path(h5_path)
        self.bands     = bands
        self.transform = transform
        self.normalise = normalise
        self._length   = 0
        self._num_bands: int = 0

        if not self.h5_path.exists():
            raise FileNotFoundError(
                f"HDF5 patch file not found: {self.h5_path}\n"
                "Run the multi-band patch generator first."
            )

        with h5py.File(self.h5_path, "r") as f:
            hr_shape = f["hr"].shape          # (N, C, H, W) or (N, H, W)
            self._length = hr_shape[0]
            self._num_bands = hr_shape[1] if len(hr_shape) == 4 else 1

            if bands is not None:
                for b in bands:
                    if b >= self._num_bands:
                        raise ValueError(
                            f"Band index {b} out of range. "
                            f"File has {self._num_bands} bands."
                        )

        effective_bands = bands if bands is not None else list(range(self._num_bands))
        logger.info(
            "MultibandSWIRDataset | %d samples | %d/%d bands | %s",
            self._length, len(effective_bands), self._num_bands, self.h5_path,
        )

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            (lr, hr): float32 tensors of shape (C, H, W) in [0, 1].
                      C = number of selected bands.
        """
        with h5py.File(self.h5_path, "r") as f:
            hr_raw: np.ndarray = f["hr"][idx]   # (C, H, W) or (H, W)
            lr_raw: np.ndarray = f["lr"][idx]

        # Handle single-band HDF5 (shape H,W) for backward compat
        if hr_raw.ndim == 2:
            hr_raw = hr_raw[np.newaxis]
            lr_raw = lr_raw[np.newaxis]

        # Band selection
        if self.bands is not None:
            hr_raw = hr_raw[self.bands]
            lr_raw = lr_raw[self.bands]

        # Optional per-band normalisation
        if self.normalise:
            hr_raw = self._normalise_bands(hr_raw)
            lr_raw = self._normalise_bands(lr_raw)

        # Albumentations (expects HWC, operate on each band separately)
        if self.transform is not None:
            hr_raw, lr_raw = self._apply_transform(hr_raw, lr_raw)

        lr_tensor = torch.from_numpy(np.ascontiguousarray(lr_raw)).float()
        hr_tensor = torch.from_numpy(np.ascontiguousarray(hr_raw)).float()
        return lr_tensor, hr_tensor

    @staticmethod
    def _normalise_bands(arr: np.ndarray) -> np.ndarray:
        """Normalise each band independently to [0, 1]."""
        out = arr.copy().astype(np.float32)
        for c in range(arr.shape[0]):
            lo, hi = float(arr[c].min()), float(arr[c].max())
            if hi > lo:
                out[c] = (arr[c] - lo) / (hi - lo)
            else:
                out[c] = 0.0
        return out

    def _apply_transform(
        self,
        hr: np.ndarray,
        lr: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply albumentations transform to all bands consistently."""
        # (C, H, W) → (H, W, C) for albumentations
        hr_hwc = hr.transpose(1, 2, 0)
        lr_hwc = lr.transpose(1, 2, 0)

        augmented = self.transform(image=hr_hwc, lr=lr_hwc)
        hr_out = augmented["image"].transpose(2, 0, 1)   # back to (C, H, W)
        lr_out = augmented["lr"].transpose(2, 0, 1)
        return hr_out, lr_out


# ---------------------------------------------------------------------------
# Multi-band Patch Generator
# ---------------------------------------------------------------------------

def build_multiband_hdf5(
    processed_dir: Path,
    patch_dir: Path,
    patch_size: int,
    stride: int,
    scale: int,
    bands: Optional[List[int]] = None,
    split: str = "train",
) -> None:
    """
    Generate multi-band HR/LR patch pairs from .npy arrays and save to HDF5.

    Input .npy files are expected to have shape (C, H, W) where C = bands,
    or (H, W) for single-band (treated as C=1).

    Args:
        processed_dir: Directory containing preprocessed .npy array files.
        patch_dir:     Output directory for HDF5 patch files.
        patch_size:    HR patch size (pixels).
        stride:        Patch extraction stride.
        scale:         Downscaling factor for LR generation.
        bands:         Band indices to include. None = all.
        split:         Dataset split label: 'train' | 'val' | 'test'.
    """
    from tqdm import tqdm
    from PIL import Image

    patch_dir.mkdir(parents=True, exist_ok=True)
    npy_files = sorted(processed_dir.glob("*.npy"))

    if not npy_files:
        logger.error("No .npy files found in %s", processed_dir)
        return

    all_hr: list[np.ndarray] = []
    all_lr: list[np.ndarray] = []

    for npy_path in tqdm(npy_files, desc=f"Multi-band {split} patches"):
        arr = np.load(npy_path).astype(np.float32)

        if arr.ndim == 2:
            arr = arr[np.newaxis]           # (H, W) → (1, H, W)

        if bands is not None:
            arr = arr[bands]               # band selection

        C, H, W = arr.shape

        # Extract spatial patches from all bands simultaneously
        for r in range(0, H - patch_size + 1, stride):
            for c in range(0, W - patch_size + 1, stride):
                hr_patch = arr[:, r:r + patch_size, c:c + patch_size]  # (C, H, W)
                lr_bands = []
                for band in range(C):
                    band_hr = hr_patch[band]
                    pil = Image.fromarray(band_hr)
                    lr_size = (patch_size // scale, patch_size // scale)
                    band_lr = np.array(
                        pil.resize(lr_size, Image.BICUBIC).resize(
                            (patch_size, patch_size), Image.BICUBIC
                        ),
                        dtype=np.float32,
                    )
                    lr_bands.append(band_lr)
                lr_patch = np.stack(lr_bands, axis=0)          # (C, H, W)

                all_hr.append(hr_patch)
                all_lr.append(lr_patch)

    if not all_hr:
        logger.error("No patches extracted. Check processed_dir and patch_size.")
        return

    hr_arr = np.stack(all_hr, axis=0).astype(np.float32)  # (N, C, H, W)
    lr_arr = np.stack(all_lr, axis=0).astype(np.float32)

    out_path = patch_dir / f"{split}_mb.h5"
    with h5py.File(out_path, "w") as f:
        f.create_dataset("hr", data=hr_arr, compression="gzip")
        f.create_dataset("lr", data=lr_arr, compression="gzip")

    logger.info(
        "Saved %d multi-band patch pairs (%d bands) → %s",
        len(hr_arr), hr_arr.shape[1], out_path,
    )


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def get_multiband_dataloader(
    h5_path: str | Path,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    bands: Optional[List[int]] = None,
    transform: Optional[Callable] = None,
    normalise: bool = False,
) -> DataLoader:
    """
    Build a DataLoader for multi-band SWIR data.

    Args:
        h5_path:      Path to the multi-band HDF5 patch file.
        batch_size:   Samples per batch.
        shuffle:      Shuffle order (True for train).
        num_workers:  DataLoader threads.
        pin_memory:   Pin host memory (auto-disabled on CPU).
        bands:        Band indices to load.
        transform:    Albumentations transform.
        normalise:    Per-band normalisation.

    Returns:
        Configured DataLoader.
    """
    dataset = MultibandSWIRDataset(
        h5_path,
        bands=bands,
        transform=transform,
        normalise=normalise,
    )
    effective_pin = pin_memory and torch.cuda.is_available()
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=effective_pin,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )
