"""
src/data/preprocess.py
=======================
Purpose:
    Modular downscaling pipeline to generate Low-Resolution (LR) and
    High-Resolution (HR) image pairs for SWIR super-resolution training.

    Implements Wald's protocol (self-supervised degradation):
        1. Treat the original image as the HR ground truth.
        2. Downscale it to produce a coarser LR version.
        3. Optionally upscale the LR back to HR spatial dimensions
           (bicubic/nearest) to feed models that expect fixed-size input.

    ┌─────────────────────────────────────────────────────┐
    │  original (HR)  ──► downscale ──► LR                │
    │                              └──► upscale ──► LR_up │
    └─────────────────────────────────────────────────────┘

    The pair (LR_up, HR) is saved for supervised training.

    Also preserves the original GeoTIFF loading / normalisation helpers
    so existing code that imports from this module continues to work.

Usage (module):
    from src.data.preprocess import generate_lr_hr_pair, batch_process

Usage (CLI):
    python -m src.data.preprocess \\
        --input_dir  data/processed \\
        --output_dir data/processed \\
        --scale      4 \\
        --interp     bicubic \\
        --noise_std  0.01
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import rasterio          # type: ignore
from tqdm import tqdm    # type: ignore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
Array    = np.ndarray
InterpMethod = Literal["nearest", "bilinear", "bicubic"]
ScaleFactor  = Literal[2, 4]

# Supported scale factors (extend as needed)
VALID_SCALES: Tuple[int, ...] = (2, 4)


# ===========================================================================
# ── Section 1: Core interpolation helpers ───────────────────────────────────
# ===========================================================================

def _get_cv2_interp(method: str) -> int:
    """
    Map a human-readable interpolation name to an OpenCV flag.

    Args:
        method: One of 'nearest', 'bilinear', 'bicubic'.

    Returns:
        cv2 interpolation constant (int).

    Raises:
        ValueError: If ``method`` is not recognised.
    """
    import cv2  # type: ignore  (deferred import — optional dependency)

    _map = {
        "nearest":  cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic":  cv2.INTER_CUBIC,
    }
    if method not in _map:
        raise ValueError(
            f"Unsupported interpolation method '{method}'. "
            f"Choose from: {list(_map.keys())}"
        )
    return _map[method]


def _resize_array(
    arr: Array,
    target_h: int,
    target_w: int,
    method: str,
) -> Array:
    """
    Resize a 2-D float32 array to (target_h, target_w) using OpenCV.

    Falls back to scikit-image if OpenCV is not installed.

    Args:
        arr:      Input float32 array, shape (H, W).
        target_h: Output height in pixels.
        target_w: Output width in pixels.
        method:   Interpolation name ('nearest', 'bilinear', 'bicubic').

    Returns:
        Resized float32 array of shape (target_h, target_w).
    """
    try:
        import cv2  # type: ignore
        flag   = _get_cv2_interp(method)
        # cv2.resize expects (width, height) — note the swap
        result = cv2.resize(arr, (target_w, target_h), interpolation=flag)
    except ImportError:
        # ── scikit-image fallback ─────────────────────────────────────────
        logger.debug("OpenCV not found, falling back to scikit-image for resize.")
        from skimage.transform import resize as sk_resize  # type: ignore
        order_map = {"nearest": 0, "bilinear": 1, "bicubic": 3}
        order = order_map.get(method, 1)
        result = sk_resize(
            arr,
            (target_h, target_w),
            order=order,
            mode="reflect",
            anti_aliasing=(order > 0),
            preserve_range=True,
        )

    return result.astype(np.float32)


# ===========================================================================
# ── Section 2: Downscale / Upscale primitives ───────────────────────────────
# ===========================================================================

def downscale_image(
    image: Array,
    scale_factor: int,
    method: InterpMethod = "bicubic",
) -> Array:
    """
    Downscale a SWIR image by ``scale_factor`` along both spatial axes.

    Args:
        image:        2-D float32 array of shape (H, W).  Values should be
                      in ``[0, 1]`` going into the pipeline.
        scale_factor: Integer downscaling factor (2 or 4).
        method:       Interpolation method used for downsampling.
                      Options: ``'nearest'``, ``'bilinear'``, ``'bicubic'``.

    Returns:
        Downscaled float32 array of shape (H // scale_factor, W // scale_factor).

    Raises:
        ValueError: If ``image`` is not 2-D or ``scale_factor`` ≤ 1.

    Example:
        >>> hr = np.random.rand(256, 256).astype(np.float32)
        >>> lr = downscale_image(hr, scale_factor=4, method="bicubic")
        >>> lr.shape
        (64, 64)
    """
    _validate_image_2d(image)
    _validate_scale_factor(scale_factor)

    H, W = image.shape
    target_h = H // scale_factor
    target_w = W // scale_factor

    if target_h == 0 or target_w == 0:
        raise ValueError(
            f"Image ({H}×{W}) is too small to downscale by ×{scale_factor}. "
            f"Minimum required size: {scale_factor}×{scale_factor}."
        )

    lr = _resize_array(image, target_h, target_w, method)
    lr = np.clip(lr, 0.0, 1.0)

    logger.debug(
        "downscale_image: %s → %s  (×%d, %s)",
        image.shape, lr.shape, scale_factor, method,
    )
    return lr


def upscale_image(
    image: Array,
    target_shape: Tuple[int, int],
    method: InterpMethod = "nearest",
) -> Array:
    """
    Upscale a LR image back to ``target_shape`` to match HR spatial dimensions.

    Using ``'nearest'`` (default) deliberately preserves pixel-block artefacts —
    this simulates how a real sensor's coarser resolution looks when stretched
    to HR grid, which is what a SR model needs to learn to reverse.

    Args:
        image:        2-D float32 LR array of shape (h, w).
        target_shape: Desired output shape ``(H, W)`` — typically the original
                      HR image dimensions.
        method:       Interpolation for upsampling.  Use ``'nearest'`` for
                      faithful degradation simulation; ``'bicubic'`` for a
                      smoother LR input.

    Returns:
        Upscaled float32 array of shape ``target_shape``.

    Example:
        >>> lr = np.random.rand(64, 64).astype(np.float32)
        >>> lr_up = upscale_image(lr, target_shape=(256, 256))
        >>> lr_up.shape
        (256, 256)
    """
    _validate_image_2d(image)

    target_h, target_w = target_shape
    lr_up = _resize_array(image, target_h, target_w, method)
    lr_up = np.clip(lr_up, 0.0, 1.0)

    logger.debug(
        "upscale_image: %s → %s  (%s)",
        image.shape, lr_up.shape, method,
    )
    return lr_up


# ===========================================================================
# ── Section 3: Noise simulation ────────────────────────────────────────────
# ===========================================================================

def add_gaussian_noise(
    image: Array,
    std: float = 0.02,
    seed: Optional[int] = None,
) -> Array:
    """
    Add zero-mean Gaussian noise to simulate sensor read noise.

    Gaussian noise is a common model for electronic/thermal noise in
    infrared sensors.

    Args:
        image: 2-D float32 array in ``[0, 1]``.
        std:   Standard deviation of the Gaussian noise (relative to [0,1]
               scale).  Typical satellite sensor: 0.01–0.03.
        seed:  Optional random seed for reproducibility.

    Returns:
        Noisy float32 array clipped to ``[0, 1]``.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=std, size=image.shape).astype(np.float32)
    noisy = np.clip(image + noise, 0.0, 1.0)
    logger.debug("Added Gaussian noise (std=%.4f) to image %s", std, image.shape)
    return noisy


def add_sensor_noise(
    image: Array,
    gaussian_std: float = 0.01,
    poisson_scale: float = 0.005,
    seed: Optional[int] = None,
) -> Array:
    """
    Simulate composite satellite sensor noise (Gaussian + Poisson shot noise).

    Poisson (photon) noise is signal-dependent — brighter pixels have more
    variance.  Combined with readout Gaussian noise, this closely models
    SWIR sensor characteristics.

    Args:
        image:         2-D float32 array in ``[0, 1]``.
        gaussian_std:  Std-dev of the additive Gaussian readout noise.
        poisson_scale: Scaling factor for Poisson shot noise intensity.
        seed:          Optional random seed.

    Returns:
        Noisy float32 array clipped to ``[0, 1]``.
    """
    rng = np.random.default_rng(seed)

    # Readout noise (signal-independent)
    gaussian = rng.normal(0.0, gaussian_std, image.shape).astype(np.float32)

    # Shot noise (signal-dependent): variance ∝ pixel intensity
    poisson = (rng.poisson(image / poisson_scale + 1e-6) * poisson_scale
               - image).astype(np.float32)

    noisy = np.clip(image + gaussian + poisson, 0.0, 1.0)
    logger.debug(
        "Added sensor noise (gaussian_std=%.4f, poisson_scale=%.4f)",
        gaussian_std, poisson_scale,
    )
    return noisy


# ===========================================================================
# ── Section 4: LR-HR pair generation ───────────────────────────────────────
# ===========================================================================

def generate_lr_hr_pair(
    image: Array,
    scale_factor: int,
    down_method:  InterpMethod = "bicubic",
    up_method:    InterpMethod = "nearest",
    noise_type:   Optional[Literal["gaussian", "sensor", "none"]] = None,
    noise_std:    float = 0.02,
    noise_seed:   Optional[int] = None,
) -> Dict[str, Array]:
    """
    Generate a (LR-upscaled, HR) training pair from a single SWIR image
    using Wald's self-supervised degradation protocol.

    Pipeline:
        ┌── HR (original) ──────────────────────────────────────► HR target
        │
        └── downscale(×scale_factor) ──► LR_small
                                    │
                           optional noise
                                    │
                         upscale → HR size ──────────────────────► LR input

    The LR input and HR target have the **same spatial dimensions**, which
    is required by most fixed-input SR architectures (e.g. SRCNN).

    Args:
        image:        Normalised float32 HR image, shape (H, W).
        scale_factor: Downsampling factor — 2 or 4.
        down_method:  Interpolation for downscaling ('nearest', 'bilinear',
                      'bicubic').  Bicubic mimics real sensor PSF best.
        up_method:    Interpolation for upscaling back to HR size.
                      'nearest' preserves blockiness for maximum degradation.
        noise_type:   Optional noise to apply to the small LR before upscaling.
                      'gaussian' | 'sensor' | None.
        noise_std:    Standard deviation for Gaussian noise component.
        noise_seed:   Optional seed for reproducible noise.

    Returns:
        Dict with keys:
            ``'hr'``       — original image (H, W) float32
            ``'lr_small'`` — downscaled image (H//s, W//s) float32
            ``'lr'``       — LR upscaled to HR size (H, W) float32

    Example:
        >>> pair = generate_lr_hr_pair(image, scale_factor=4)
        >>> pair['lr'].shape, pair['hr'].shape
        ((256, 256), (256, 256))
    """
    _validate_image_2d(image)
    _validate_scale_factor(scale_factor)

    # ── Ensure input is float32 in [0, 1] ────────────────────────────────
    hr = np.clip(image.astype(np.float32), 0.0, 1.0)

    # ── Step 1: Downscale → LR (small) ───────────────────────────────────
    lr_small = downscale_image(hr, scale_factor, method=down_method)

    # ── Step 2: Optional noise on LR ─────────────────────────────────────
    if noise_type == "gaussian":
        lr_small = add_gaussian_noise(lr_small, std=noise_std, seed=noise_seed)
    elif noise_type == "sensor":
        lr_small = add_sensor_noise(lr_small, gaussian_std=noise_std, seed=noise_seed)
    elif noise_type not in (None, "none"):
        raise ValueError(f"Unknown noise_type '{noise_type}'. Use 'gaussian', 'sensor', or None.")

    # ── Step 3: Upscale LR back to HR size ───────────────────────────────
    lr_up = upscale_image(lr_small, target_shape=hr.shape, method=up_method)

    # ── Sanity checks ─────────────────────────────────────────────────────
    assert lr_up.shape == hr.shape, (
        f"Shape mismatch: lr={lr_up.shape}, hr={hr.shape}. "
        "This should never happen — please open a bug report."
    )

    logger.info(
        "Generated LR-HR pair | scale=×%d | HR=%s | LR_small=%s | LR_up=%s",
        scale_factor, hr.shape, lr_small.shape, lr_up.shape,
    )

    return {
        "hr":       hr,
        "lr_small": lr_small,
        "lr":       lr_up,
    }


def generate_multi_scale_pairs(
    image: Array,
    scales: Tuple[int, ...] = (2, 4),
    **kwargs,
) -> Dict[int, Dict[str, Array]]:
    """
    Generate LR-HR pairs for multiple scale factors in one call.

    Args:
        image:  Normalised float32 HR image, shape (H, W).
        scales: Tuple of scale factors to generate (default: (2, 4)).
        **kwargs: Additional keyword arguments forwarded to
                  :func:`generate_lr_hr_pair`.

    Returns:
        Dict mapping each scale factor to its ``generate_lr_hr_pair`` output.

    Example:
        >>> pairs = generate_multi_scale_pairs(image, scales=(2, 4))
        >>> pairs[4]['lr'].shape
        (256, 256)
    """
    return {s: generate_lr_hr_pair(image, scale_factor=s, **kwargs) for s in scales}


# ===========================================================================
# ── Section 5: Batch processing ────────────────────────────────────────────
# ===========================================================================

def batch_process(
    input_dir:   Union[str, Path],
    output_dir:  Union[str, Path],
    scale_factor: int = 4,
    down_method:  InterpMethod = "bicubic",
    up_method:    InterpMethod = "nearest",
    noise_type:   Optional[str] = None,
    noise_std:    float = 0.02,
    extensions:   Tuple[str, ...] = (".npy", ".tif", ".tiff"),
    overwrite:    bool = False,
) -> List[Path]:
    """
    Batch-process all SWIR images in ``input_dir`` and save LR / HR pairs.

    Output layout:
        <output_dir>/lr/  ← LR images upscaled to HR size (ready for model)
        <output_dir>/hr/  ← HR (original) images
        <output_dir>/lr_small/  ← raw downscaled LR (for analysis)

    Each output file is a ``.npy`` float32 array with the same stem as the
    input file.

    Args:
        input_dir:    Directory containing normalised SWIR ``.npy`` or
                      ``.tif`` files (output of ``data_loader.py``).
        output_dir:   Root directory for LR/HR output pairs.
        scale_factor: Downscaling factor (2 or 4).
        down_method:  Downscaling interpolation method.
        up_method:    Upscaling interpolation method.
        noise_type:   Optional noise type ('gaussian', 'sensor', or None).
        noise_std:    Noise standard deviation.
        extensions:   File extensions to process.
        overwrite:    If False, skip files that already exist in output.

    Returns:
        List of Paths to processed HR output files.

    Raises:
        FileNotFoundError: If ``input_dir`` does not exist.
    """
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Collect all supported files
    files: List[Path] = []
    for ext in extensions:
        files.extend(sorted(input_dir.glob(f"*{ext}")))

    if not files:
        logger.warning(
            "No files with extensions %s found in %s", extensions, input_dir
        )
        return []

    # Create output sub-directories
    lr_dir       = output_dir / "lr"
    hr_dir       = output_dir / "hr"
    lr_small_dir = output_dir / "lr_small"
    for d in (lr_dir, hr_dir, lr_small_dir):
        d.mkdir(parents=True, exist_ok=True)

    processed: List[Path] = []

    for file_path in tqdm(files, desc=f"Batch processing (×{scale_factor})"):
        stem     = file_path.stem
        hr_out   = hr_dir       / f"{stem}.npy"
        lr_out   = lr_dir       / f"{stem}.npy"
        lrs_out  = lr_small_dir / f"{stem}.npy"

        if not overwrite and hr_out.exists() and lr_out.exists():
            logger.debug("Skipping (already exists): %s", stem)
            continue

        # ── Load image ────────────────────────────────────────────────────
        try:
            image = _load_any(file_path)
        except Exception as exc:
            logger.error("Failed to load %s: %s", file_path.name, exc)
            continue

        # ── Generate pair ─────────────────────────────────────────────────
        try:
            pair = generate_lr_hr_pair(
                image,
                scale_factor=scale_factor,
                down_method=down_method,
                up_method=up_method,
                noise_type=noise_type,
                noise_std=noise_std,
            )
        except Exception as exc:
            logger.error("Failed to process %s: %s", file_path.name, exc)
            continue

        # ── Save ─────────────────────────────────────────────────────────
        np.save(hr_out,  pair["hr"])
        np.save(lr_out,  pair["lr"])
        np.save(lrs_out, pair["lr_small"])
        processed.append(hr_out)
        logger.info("Saved pair: %s", stem)

    logger.info("Batch complete — %d / %d files processed.", len(processed), len(files))
    return processed


# ===========================================================================
# ── Section 6: Visualisation ────────────────────────────────────────────────
# ===========================================================================

def visualize_lr_hr_pair(
    pair: Dict[str, Array],
    title_prefix: str = "INSAT-3DR SWIR",
    cmap: str = "gray",
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (14, 4),
) -> None:
    """
    Display a 4-panel comparison figure:
        Original HR | Small LR | LR (upscaled) | Difference map

    The difference map (HR − LR_up) highlights high-frequency information
    lost during downscaling — this is exactly what the SR model must recover.

    Args:
        pair:         Dict returned by :func:`generate_lr_hr_pair` with keys
                      ``'hr'``, ``'lr_small'``, ``'lr'``.
        title_prefix: Prefix for the figure title.
        cmap:         Matplotlib colormap (default: ``'gray'``).
        save_path:    If given, save figure instead of showing.
        figsize:      Figure width × height in inches.

    Example:
        >>> pair = generate_lr_hr_pair(image, scale_factor=4)
        >>> visualize_lr_hr_pair(pair, title_prefix="Scene 001")
    """
    hr       = pair["hr"]
    lr_small = pair["lr_small"]
    lr_up    = pair["lr"]
    diff     = np.abs(hr - lr_up)   # high-frequency detail lost

    # Compute PSNR for the pair (simple metric without importing evaluation)
    mse  = float(np.mean((hr - lr_up) ** 2))
    psnr = float(10 * np.log10(1.0 / max(mse, 1e-10)))

    fig, axes = plt.subplots(1, 4, figsize=figsize)
    fig.suptitle(
        f"{title_prefix} — LR / HR Pair  |  PSNR: {psnr:.2f} dB",
        fontsize=13, y=1.02,
    )

    panels = [
        (hr,       f"HR (original)\n{hr.shape[0]}×{hr.shape[1]}",         cmap,    None),
        (lr_small, f"LR (downscaled)\n{lr_small.shape[0]}×{lr_small.shape[1]}", cmap, None),
        (lr_up,    f"LR Upscaled\n{lr_up.shape[0]}×{lr_up.shape[1]}",     cmap,    None),
        (diff,     "Difference |HR − LR↑|\n(SR model must recover this)", "hot",  None),
    ]

    for ax, (img, label, cm, _) in zip(axes, panels):
        im = ax.imshow(img, cmap=cm, interpolation="nearest",
                       vmin=0, vmax=1 if cm != "hot" else None)
        ax.set_title(label, fontsize=9)
        ax.axis("off")
        # Mini-colorbar per panel
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved visualisation → %s", save_path)
        plt.close(fig)
    else:
        plt.show()


# ===========================================================================
# ── Section 7: Original GeoTIFF helpers (preserved for backward compat) ─────
# ===========================================================================

def load_image(path: Union[str, Path]) -> np.ndarray:
    """
    Load a single-band (SWIR) GeoTIFF and return a float32 NumPy array.

    Args:
        path: Path to the ``.tif`` file.

    Returns:
        2-D float32 array of shape (H, W).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    with rasterio.open(path) as src:
        image = src.read(1).astype(np.float32)
    logger.debug("Loaded image %s, shape=%s", path.name, image.shape)
    return image


def normalize(
    image: np.ndarray,
    method: str = "minmax",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """
    Normalise pixel values to [0, 1].

    Args:
        image:  Input float32 array.
        method: ``'minmax'`` (default) or ``'zscore'`` (not yet implemented).
        vmin:   Optional fixed minimum (minmax only).
        vmax:   Optional fixed maximum (minmax only).

    Returns:
        Normalised float32 array with same shape as ``image``.
    """
    if method == "minmax":
        lo = vmin if vmin is not None else float(image.min())
        hi = vmax if vmax is not None else float(image.max())
        if hi - lo < 1e-8:
            logger.warning("Image has near-zero dynamic range; returning zeros.")
            return np.zeros_like(image)
        return ((image - lo) / (hi - lo)).astype(np.float32)
    raise NotImplementedError(f"Normalisation method '{method}' not yet implemented.")


def preprocess_directory(raw_dir: Path, processed_dir: Path) -> None:
    """
    Batch-process all GeoTIFFs in ``raw_dir`` → save normalised .npy to
    ``processed_dir``.

    Args:
        raw_dir:       Directory containing raw ``.tif`` files.
        processed_dir: Output directory for processed ``.npy`` files.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    tif_files = sorted(raw_dir.glob("*.tif"))

    if not tif_files:
        logger.warning("No .tif files found in %s", raw_dir)
        return

    for tif in tif_files:
        image = load_image(tif)
        image = normalize(image)
        out_path = processed_dir / tif.with_suffix(".npy").name
        np.save(out_path, image)
        logger.info("Saved processed image → %s", out_path)


# ===========================================================================
# ── Section 8: Internal validators ─────────────────────────────────────────
# ===========================================================================

def _validate_image_2d(image: Array) -> None:
    """Raise ValueError if ``image`` is not a 2-D array."""
    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2-D (H, W) array, got shape {image.shape}. "
            "Use squeeze() or select a single band before calling this function."
        )


def _validate_scale_factor(scale_factor: int) -> None:
    """Raise ValueError if ``scale_factor`` is not in VALID_SCALES."""
    if scale_factor not in VALID_SCALES:
        raise ValueError(
            f"Unsupported scale_factor={scale_factor}. "
            f"Supported values: {VALID_SCALES}. "
            "Add it to VALID_SCALES if intentional."
        )


def _load_any(file_path: Path) -> Array:
    """
    Load a SWIR image from ``.npy`` or ``.tif`` / ``.tiff``.

    Args:
        file_path: Path to input file.

    Returns:
        float32 array of shape (H, W), normalised to [0, 1].
    """
    ext = file_path.suffix.lower()
    if ext == ".npy":
        arr = np.load(file_path).astype(np.float32)
        arr = arr.squeeze()
        if arr.ndim != 2:
            raise ValueError(
                f"{file_path.name}: loaded .npy has shape {arr.shape} "
                "after squeeze — expected 2-D."
            )
        # Re-normalise in case values are outside [0, 1]
        if arr.max() > 1.01:
            arr = normalize(arr)
        return arr
    elif ext in (".tif", ".tiff"):
        arr = load_image(file_path)
        return normalize(arr)
    else:
        raise ValueError(
            f"Unsupported input extension '{ext}'. "
            "Use .npy or .tif / .tiff files."
        )


# ===========================================================================
# ── Section 9: Config-driven entrypoint ────────────────────────────────────
# ===========================================================================

def process_from_config(config_path: Union[str, Path]) -> None:
    """
    Run the full preprocessing pipeline driven by ``configs/config.yaml``.

    Reads:
        cfg.paths.processed_dir  → input directory (normalised .npy files)
        cfg.paths.processed_dir  → output root  (data/processed/lr + hr)
        cfg.data.scale_factor    → downscaling factor
        cfg.training.seed        → noise seed

    Args:
        config_path: Path to the YAML config file.
    """
    from src.utils.config_loader import load_config

    cfg = load_config(config_path)

    batch_process(
        input_dir=Path(cfg.paths.processed_dir),
        output_dir=Path(cfg.paths.processed_dir),
        scale_factor=cfg.data.scale_factor,
    )


# ===========================================================================
# ── CLI entry point ─────────────────────────────────────────────────────────
# ===========================================================================

def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.preprocess",
        description=(
            "INSAT-3DR SWIR — LR/HR pair generation pipeline.\n"
            "Implements Wald's protocol: downscale → (noise) → upscale."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic 4× degradation, bicubic down / nearest up
  python -m src.data.preprocess --input_dir data/processed --output_dir data/processed --scale 4

  # Add Gaussian noise + 2× scale
  python -m src.data.preprocess --input_dir data/processed --output_dir data/processed \\
      --scale 2 --noise gaussian --noise_std 0.015

  # Use config file (reads paths + scale from configs/config.yaml)
  python -m src.data.preprocess --config configs/config.yaml
        """,
    )

    parser.add_argument("--config",      type=str,   default=None,
                        help="Path to config.yaml. Overrides all other args if given.")
    parser.add_argument("--input_dir",   type=str,   default="data/processed",
                        help="Directory containing normalised .npy or .tif images.")
    parser.add_argument("--output_dir",  type=str,   default="data/processed",
                        help="Root output dir (lr/, hr/, lr_small/ created inside).")
    parser.add_argument("--scale",       type=int,   default=4, choices=[2, 4],
                        help="Downscaling factor (default: 4).")
    parser.add_argument("--down",        type=str,   default="bicubic",
                        choices=["nearest", "bilinear", "bicubic"],
                        help="Downscaling interpolation (default: bicubic).")
    parser.add_argument("--up",          type=str,   default="nearest",
                        choices=["nearest", "bilinear", "bicubic"],
                        help="Upscaling interpolation (default: nearest).")
    parser.add_argument("--noise",       type=str,   default=None,
                        choices=["gaussian", "sensor"],
                        help="Optional noise to add to LR image.")
    parser.add_argument("--noise_std",   type=float, default=0.02,
                        help="Noise standard deviation (default: 0.02).")
    parser.add_argument("--overwrite",   action="store_true",
                        help="Overwrite existing output files.")
    parser.add_argument("--visualize",   action="store_true",
                        help="Show a preview pair from the first processed image.")
    return parser


if __name__ == "__main__":
    from src.utils.logger import get_logger

    log = get_logger(__name__, level=logging.INFO)
    args = _build_cli_parser().parse_args()

    # ── Config-driven mode ────────────────────────────────────────────────
    if args.config:
        log.info("Running from config: %s", args.config)
        process_from_config(args.config)

    # ── Manual args mode ──────────────────────────────────────────────────
    else:
        log.info(
            "Starting batch processing — input: %s | output: %s | scale: ×%d",
            args.input_dir, args.output_dir, args.scale,
        )
        processed = batch_process(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            scale_factor=args.scale,
            down_method=args.down,
            up_method=args.up,
            noise_type=args.noise,
            noise_std=args.noise_std,
            overwrite=args.overwrite,
        )

        if args.visualize and processed:
            # Load the first output pair and display it
            stem = processed[0].stem
            out  = Path(args.output_dir)
            pair = {
                "hr":       np.load(out / "hr"       / f"{stem}.npy"),
                "lr":       np.load(out / "lr"       / f"{stem}.npy"),
                "lr_small": np.load(out / "lr_small" / f"{stem}.npy"),
            }
            visualize_lr_hr_pair(pair, title_prefix=stem)
