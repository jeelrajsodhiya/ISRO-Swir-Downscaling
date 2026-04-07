"""
src/data/dataset.py
--------------------
Purpose:
    PyTorch Dataset that reads HR / LR patch pairs from an HDF5 file
    and applies optional albumentations augmentations.

    GPU-optimised: all patch data is loaded into RAM once at init time,
    eliminating per-sample HDF5 open/close overhead that would otherwise
    starve the GPU waiting for file I/O.

    Compatible with torch.utils.data.DataLoader.
"""

import logging
import platform
from pathlib import Path
from typing import Callable, Optional, Tuple

import h5py         # type: ignore
import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Augmentation factory
# ---------------------------------------------------------------------------

def build_augmentation(enabled: bool = True):
    """
    Build a standard spatial augmentation pipeline using albumentations.

    Augmentations applied (only spatial — no colour/intensity changes
    since SWIR images have physical interpretations):
        - HorizontalFlip  (p=0.5)
        - VerticalFlip    (p=0.5)
        - RandomRotate90  (p=0.5)

    Args:
        enabled: If False, returns None (no augmentation).

    Returns:
        An albumentations Compose transform, or None.
    """
    if not enabled:
        return None

    try:
        import albumentations as A  # type: ignore
        transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ],
            additional_targets={"lr": "image"},   # apply same transform to LR
        )
        return transform
    except ImportError:
        logger.warning("albumentations not installed — augmentation disabled.")
        return None


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SWIRDataset(Dataset):
    """
    Dataset for SWIR super-resolution patch pairs stored in HDF5 format.

    GPU-optimised strategy
    ----------------------
    All LR and HR patches are loaded into RAM at ``__init__`` time as
    contiguous float32 NumPy arrays.  This means ``__getitem__`` never
    touches the disk, so the CPU data-pipeline never blocks the GPU.

    Memory estimate: 383 MB .h5  →  ~383 MB RAM per split.
    Both train + val together use under 1 GB, well within normal limits.

    Each sample is a (lr_tensor, hr_tensor) pair where tensors have
    shape (1, H, W) — single-channel SWIR band.

    Args:
        h5_path:   Path to the .h5 file produced by patch_generator.py.
        transform: Optional albumentations Compose object applied to the
                   (lr, hr) numpy pair before tensor conversion.
    """

    def __init__(
        self,
        h5_path: str | Path,
        transform: Optional[Callable] = None,
    ) -> None:
        self.h5_path  = Path(h5_path)
        self.transform = transform

        if not self.h5_path.exists():
            raise FileNotFoundError(
                f"HDF5 patch file not found: {self.h5_path}\n"
                "Run patch_generator.py first."
            )

        # ── Load entire dataset into RAM once ────────────────────────────
        logger.info("Loading %s into RAM…", self.h5_path.name)
        with h5py.File(self.h5_path, "r") as f:
            # Read as contiguous float32 arrays: shape (N, H, W)
            self._lr: np.ndarray = f["lr"][:].astype(np.float32)
            self._hr: np.ndarray = f["hr"][:].astype(np.float32)

        self._length = self._lr.shape[0]
        mem_mb = (self._lr.nbytes + self._hr.nbytes) / 1024 / 1024
        logger.info(
            "SWIRDataset ready: %d samples | RAM used: %.1f MB | source: %s",
            self._length, mem_mb, self.h5_path,
        )

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            (lr, hr): float32 tensors of shape (1, H, W) in [0, 1].
        """
        # Direct RAM access — zero disk I/O
        lr: np.ndarray = self._lr[idx]   # (H, W) float32
        hr: np.ndarray = self._hr[idx]   # (H, W) float32

        # Albumentations augmentation (spatial transforms only)
        if self.transform is not None:
            hr_3d = hr[..., np.newaxis]   # (H, W, 1)
            lr_3d = lr[..., np.newaxis]   # (H, W, 1)

            augmented = self.transform(image=hr_3d, lr=lr_3d)
            hr = augmented["image"][..., 0]
            lr = augmented["lr"][..., 0]

        # Add channel dim: (H, W) → (1, H, W)
        lr_tensor = torch.from_numpy(np.ascontiguousarray(lr)).unsqueeze(0)
        hr_tensor = torch.from_numpy(np.ascontiguousarray(hr)).unsqueeze(0)

        return lr_tensor, hr_tensor


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def get_dataloader(
    h5_path: str | Path,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    transform: Optional[Callable] = None,
) -> torch.utils.data.DataLoader:
    """
    Convenience wrapper to build a DataLoader from an HDF5 patch file.

    Windows note
    ------------
    Windows uses ``spawn`` semantics for multiprocessing, which carries
    significant overhead and can actually *reduce* throughput compared to
    a single worker when each sample is already fast (RAM-resident data).
    We therefore force ``num_workers=0`` on Windows automatically.

    Args:
        h5_path:     Path to the .h5 file.
        batch_size:  Number of samples per batch.
        shuffle:     Whether to shuffle (True for train, False for val/test).
        num_workers: DataLoader worker threads (ignored on Windows → 0).
        pin_memory:  Pin host memory for faster GPU transfers.
                     Automatically disabled when no CUDA device is available.
        transform:   Optional albumentations augmentation pipeline.

    Returns:
        Configured DataLoader.
    """
    dataset = SWIRDataset(h5_path, transform=transform)

    # Windows multiprocessing with spawn is slower than single-threaded
    # for RAM-resident data; force num_workers=0 on Windows.
    if platform.system() == "Windows":
        effective_workers = 0
        if num_workers > 0:
            logger.info(
                "Windows detected: overriding num_workers %d → 0 "
                "(spawn multiprocessing adds overhead for RAM-resident data).",
                num_workers,
            )
    else:
        effective_workers = num_workers

    # Disable pin_memory on CPU to avoid the DataLoader warning
    effective_pin_memory = pin_memory and torch.cuda.is_available()

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=effective_workers,
        pin_memory=effective_pin_memory,
        drop_last=True,                           # keeps batch sizes uniform → better GPU utilisation
        persistent_workers=(effective_workers > 0),
        prefetch_factor=4 if effective_workers > 0 else None,
    )
