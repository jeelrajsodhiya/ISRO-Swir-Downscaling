"""
src/data/data_loader.py
========================
Purpose:
    Modular data loading pipeline for INSAT-3DR Short-Wave Infrared (SWIR)
    band data.

    Supports three common satellite data file formats:
        • NetCDF  (.nc)  — via xarray
        • HDF5    (.h5)  — via h5py
        • GeoTIFF (.tif) — via rasterio

    All loaders return a normalised float32 NumPy array of shape (H, W),
    ready for downstream patch generation and model training.

INSAT-3DR SWIR notes:
    • SWIR band is typically stored as DN (Digital Number) values
    • Invalid / fill values are commonly 0, 65535, or NaN depending on format
    • Spatial resolution: ~1 km for INSAT-3DR SWIR band

Usage:
    from src.data.data_loader import load_swir, visualize_image, print_metadata

    image = load_swir("path/to/file.nc", variable="SWIR")
    print_metadata("path/to/file.nc")
    visualize_image(image, title="INSAT-3DR SWIR")
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

# ── Optional heavy imports are deferred to individual loaders ──────────────
# This keeps import time low when only one format is needed.

logger = logging.getLogger(__name__)


# =============================================================================
# Constants
# =============================================================================

# Common HDF5 dataset paths used in INSAT-3DR products.
# Adjust if your specific product has a different internal structure.
_INSAT_HDF5_SWIR_KEYS = [
    "SWIR",
    "IMG_SWIR",
    "Data/SWIR",
    "SWIR_Counts",
]

# DN value used by ISRO to mark missing / invalid pixels in INSAT products
_INSAT_FILL_VALUE_DN = 0          # raw DN fill (16-bit products)
_INSAT_FILL_VALUE_HIGH = 65535    # saturation / bad pixel marker


# =============================================================================
# Format detection
# =============================================================================

def detect_format(file_path: Union[str, Path]) -> str:
    """
    Infer file format from the file extension.

    Args:
        file_path: Path to the data file.

    Returns:
        One of ``'netcdf'``, ``'hdf5'``, or ``'geotiff'``.

    Raises:
        ValueError: If the extension is not recognised.
    """
    suffix = Path(file_path).suffix.lower()
    _map = {
        ".nc":   "netcdf",
        ".nc4":  "netcdf",
        ".h5":   "hdf5",
        ".he5":  "hdf5",
        ".hdf5": "hdf5",
        ".hdf":  "hdf5",
        ".tif":  "geotiff",
        ".tiff": "geotiff",
    }
    if suffix not in _map:
        raise ValueError(
            f"Unsupported file extension '{suffix}'. "
            f"Supported: {list(_map.keys())}"
        )
    return _map[suffix]


# =============================================================================
# Individual format loaders
# =============================================================================

def load_netcdf(
    file_path: Union[str, Path],
    variable: Optional[str] = None,
) -> np.ndarray:
    """
    Load a SWIR band from a NetCDF (.nc / .nc4) file using xarray.

    INSAT-3DR NetCDF products typically store SWIR DN values in a variable
    named ``'IMG_SWIR'`` or ``'SWIR'`` with dimensions ``(y, x)`` or
    ``(time, y, x)``.

    Args:
        file_path: Path to the NetCDF file.
        variable:  Name of the variable to read. If ``None``, the function
                   attempts to auto-detect the SWIR variable.

    Returns:
        Raw float32 NumPy array of shape ``(H, W)``.  Values are DN counts
        and have **not** been normalised yet — call :func:`preprocess` next.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError:          If the requested variable is absent.
        ValueError:        If no SWIR variable can be auto-detected.
    """
    try:
        import xarray as xr  # type: ignore
    except ImportError as exc:
        raise ImportError("xarray is required for NetCDF loading. "
                          "Install with: pip install xarray") from exc

    file_path = Path(file_path)
    _assert_file_exists(file_path)
    logger.info("Loading NetCDF: %s", file_path.name)

    ds = xr.open_dataset(file_path, engine="netcdf4")

    # ── Variable selection ────────────────────────────────────────────────
    if variable is not None:
        if variable not in ds:
            raise KeyError(
                f"Variable '{variable}' not found in {file_path.name}. "
                f"Available: {list(ds.data_vars)}"
            )
        da = ds[variable]
    else:
        # Auto-detect: look for known SWIR variable names (case-insensitive)
        da = _autodetect_variable(ds, file_path)

    # ── Squeeze any length-1 dimensions (e.g. time) ───────────────────────
    # INSAT products sometimes include a single-step time dim
    arr = da.squeeze().values.astype(np.float32)

    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2-D array after squeeze, got shape {arr.shape}. "
            "Specify the correct `variable` or pre-process the source file."
        )

    ds.close()
    logger.debug("Loaded NetCDF variable shape: %s", arr.shape)
    return arr


def load_hdf5(
    file_path: Union[str, Path],
    dataset_key: Optional[str] = None,
) -> np.ndarray:
    """
    Load a SWIR band from an HDF5 (.h5 / .he5) file using h5py.

    INSAT-3DR HDF5 products (e.g. INSAT3D_MRG or Level-1B) store image
    data as 16-bit unsigned integer datasets.  Common keys:
    ``IMG_SWIR``, ``SWIR``, ``Data/SWIR``.

    Args:
        file_path:   Path to the HDF5 file.
        dataset_key: Internal HDF5 path to the dataset (e.g. ``'IMG_SWIR'``).
                     If ``None``, the function scans for known SWIR keys.

    Returns:
        Raw float32 NumPy array of shape ``(H, W)``.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError:          If no SWIR dataset is found.
    """
    try:
        import h5py  # type: ignore
    except ImportError as exc:
        raise ImportError("h5py is required for HDF5 loading. "
                          "Install with: pip install h5py") from exc

    file_path = Path(file_path)
    _assert_file_exists(file_path)
    logger.info("Loading HDF5: %s", file_path.name)

    with h5py.File(file_path, "r") as f:
        key = dataset_key or _find_hdf5_swir_key(f, file_path)
        dataset = f[key]

        # Read into NumPy — h5py lazy-loads by default
        arr = dataset[()].astype(np.float32)

    # ── Squeeze extra dims if shape is (1, H, W) or (H, W, 1) ────────────
    arr = arr.squeeze()

    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2-D array after squeeze, got shape {arr.shape}. "
            f"Check dataset key '{key}'."
        )

    logger.debug("Loaded HDF5 dataset '%s', shape: %s", key, arr.shape)
    return arr


def load_geotiff(
    file_path: Union[str, Path],
    band: int = 1,
) -> np.ndarray:
    """
    Load a SWIR band from a GeoTIFF (.tif / .tiff) file using rasterio.

    GeoTIFF files exported from tools like QGIS or GDAL may contain
    multiple bands.  Use ``band=1`` for single-band SWIR products.

    Args:
        file_path: Path to the GeoTIFF file.
        band:      1-indexed band number to read (default: 1).

    Returns:
        Raw float32 NumPy array of shape ``(H, W)``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError:        If the requested band index is out of range.
    """
    try:
        import rasterio  # type: ignore
    except ImportError as exc:
        raise ImportError("rasterio is required for GeoTIFF loading. "
                          "Install with: pip install rasterio") from exc

    file_path = Path(file_path)
    _assert_file_exists(file_path)
    logger.info("Loading GeoTIFF: %s (band %d)", file_path.name, band)

    with rasterio.open(file_path) as src:
        if band > src.count:
            raise ValueError(
                f"Requested band {band} but file has only {src.count} band(s)."
            )
        # rasterio returns (H, W) for a single band read
        arr = src.read(band).astype(np.float32)

    logger.debug("Loaded GeoTIFF band %d, shape: %s", band, arr.shape)
    return arr


# =============================================================================
# Unified entry point
# =============================================================================

def load_swir(
    file_path: Union[str, Path],
    variable: Optional[str] = None,
    dataset_key: Optional[str] = None,
    band: int = 1,
    fill_value: Optional[float] = None,
    normalize: bool = True,
) -> np.ndarray:
    """
    Unified SWIR loader — detect format, load, preprocess, and return a
    clean float32 array ready for model input.

    This is the **primary public API** of this module.

    Args:
        file_path:   Path to the input file (.nc, .h5, or .tif).
        variable:    NetCDF variable name (optional; auto-detected if None).
        dataset_key: HDF5 dataset path (optional; auto-detected if None).
        band:        GeoTIFF band index (default: 1).
        fill_value:  Custom fill / invalid pixel value to mask before
                     normalisation.  If None, common INSAT fill values are
                     applied automatically.
        normalize:   If True (default), normalise output to [0, 1].

    Returns:
        Preprocessed float32 NumPy array of shape ``(H, W)``
        with values in ``[0, 1]`` (if ``normalize=True``).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError:        If the format is not supported.
        RuntimeError:      If the file is empty or corrupted.

    Example:
        >>> image = load_swir("INSAT3DR_L1B_20240101.nc", variable="IMG_SWIR")
        >>> print(image.shape, image.min(), image.max())
        (2816, 2816) 0.0 1.0
    """
    file_path = Path(file_path)
    fmt = detect_format(file_path)
    logger.info("Detected format: %s", fmt)

    # ── Load raw data ─────────────────────────────────────────────────────
    if fmt == "netcdf":
        raw = load_netcdf(file_path, variable=variable)
    elif fmt == "hdf5":
        raw = load_hdf5(file_path, dataset_key=dataset_key)
    elif fmt == "geotiff":
        raw = load_geotiff(file_path, band=band)
    else:
        # Should never reach here thanks to detect_format(), but defensive
        raise ValueError(f"Unhandled format: {fmt}")

    # ── Validate non-empty ────────────────────────────────────────────────
    if raw.size == 0:
        raise RuntimeError(f"Loaded array is empty for file: {file_path}")

    # ── Preprocess ────────────────────────────────────────────────────────
    processed = preprocess(raw, fill_value=fill_value, normalize=normalize)
    return processed


# =============================================================================
# Preprocessing
# =============================================================================

def preprocess(
    arr: np.ndarray,
    fill_value: Optional[float] = None,
    normalize: bool = True,
) -> np.ndarray:
    """
    Clean and normalise a raw SWIR DN array.

    Pipeline:
        1. Cast to float32
        2. Mask INSAT fill / invalid values → NaN
        3. Replace NaN with the image median (inpainting placeholder)
        4. Clip negative DN values to 0 (sensor noise artefacts)
        5. Normalise to [0, 1] using per-image min-max scaling

    Args:
        arr:        Raw 2-D float32 array (DN counts).
        fill_value: Additional fill value to mask (besides auto-detected ones).
        normalize:  Apply min-max normalisation (default: True).

    Returns:
        Cleaned and optionally normalised float32 array of shape ``(H, W)``.
    """
    arr = arr.astype(np.float32)

    # ── Step 1: Mask known INSAT fill values ──────────────────────────────
    # Raw DN of 0 or 65535 are not valid radiance measurements
    arr[arr == _INSAT_FILL_VALUE_DN]   = np.nan
    arr[arr == _INSAT_FILL_VALUE_HIGH] = np.nan

    # Mask any user-supplied custom fill value
    if fill_value is not None:
        arr[arr == fill_value] = np.nan

    # ── Step 2: Replace NaN with median (simple gap-filling) ──────────────
    nan_count = int(np.isnan(arr).sum())
    if nan_count > 0:
        logger.warning(
            "Found %d invalid/NaN pixels (%.2f%%). Replacing with median.",
            nan_count,
            100.0 * nan_count / arr.size,
        )
        median_val = float(np.nanmedian(arr))
        arr = np.where(np.isnan(arr), median_val, arr)

    # ── Step 3: Clip negative values (sensor noise, offset artefacts) ─────
    arr = np.clip(arr, a_min=0.0, a_max=None)

    # ── Step 4: Normalise to [0, 1] ───────────────────────────────────────
    if normalize:
        arr = _minmax_normalize(arr)

    logger.debug(
        "Preprocessing complete — shape: %s, min: %.4f, max: %.4f",
        arr.shape, arr.min(), arr.max(),
    )
    return arr


def _minmax_normalize(arr: np.ndarray) -> np.ndarray:
    """
    Min-max normalise a float32 array to ``[0, 1]``.

    Returns a zero array if the dynamic range is near zero (e.g. all-constant
    image), rather than dividing by near-zero.

    Args:
        arr: Input float32 array.

    Returns:
        Normalised float32 array with same shape as ``arr``.
    """
    lo, hi = arr.min(), arr.max()
    if (hi - lo) < 1e-8:
        logger.warning(
            "Image has near-zero dynamic range (min=%.4f, max=%.4f). "
            "Returning zero array.", lo, hi
        )
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


# =============================================================================
# Optional resizing utility
# =============================================================================

def resize_image(
    arr: np.ndarray,
    target_size: Tuple[int, int],
    order: int = 3,
) -> np.ndarray:
    """
    Resize a 2-D image array to ``target_size`` using scikit-image.

    Useful for quick experiments when you need a fixed input resolution
    without running the full patch-generation pipeline.

    Args:
        arr:         Input float32 array of shape ``(H, W)``.
        target_size: Desired output shape ``(H_new, W_new)``.
        order:       Spline interpolation order (0=nearest, 1=bilinear,
                     3=bicubic).  Default: 3 (bicubic).

    Returns:
        Resized float32 array of shape ``target_size``.

    Example:
        >>> small = resize_image(image, target_size=(256, 256))
    """
    try:
        from skimage.transform import resize as sk_resize  # type: ignore
    except ImportError as exc:
        raise ImportError("scikit-image is required for resizing. "
                          "Install with: pip install scikit-image") from exc

    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array, got shape {arr.shape}.")

    resized = sk_resize(
        arr,
        output_shape=target_size,
        order=order,
        mode="reflect",
        anti_aliasing=(order > 0),
        preserve_range=True,
    ).astype(np.float32)

    logger.info(
        "Resized image: %s → %s", arr.shape, resized.shape
    )
    return resized


# =============================================================================
# Metadata utility
# =============================================================================

def print_metadata(file_path: Union[str, Path]) -> None:
    """
    Log (and print) key metadata for a SWIR file without loading all data.

    Reported fields:
        • File name, size on disk
        • Format (NetCDF / HDF5 / GeoTIFF)
        • Dimensions / shape
        • Data type
        • Min / max values (sampled, not full array)
        • CRS / projection (GeoTIFF only)

    Args:
        file_path: Path to any supported file type.

    Example:
        >>> print_metadata("INSAT3DR_20240615.nc")
        ────────────────────────────────────────
        File      : INSAT3DR_20240615.nc
        Format    : NetCDF
        Size      : 12.4 MB
        Variable  : IMG_SWIR
        Shape     : (2816, 2816)
        Dtype     : float32
        Min / Max : 0.0 / 1023.0
        ────────────────────────────────────────
    """
    file_path = Path(file_path)
    _assert_file_exists(file_path)

    fmt = detect_format(file_path)
    size_mb = file_path.stat().st_size / (1024 ** 2)

    _sep = "─" * 44

    lines = [
        _sep,
        f"  File      : {file_path.name}",
        f"  Format    : {fmt.upper()}",
        f"  Size      : {size_mb:.2f} MB",
    ]

    try:
        if fmt == "netcdf":
            lines += _netcdf_metadata(file_path)
        elif fmt == "hdf5":
            lines += _hdf5_metadata(file_path)
        elif fmt == "geotiff":
            lines += _geotiff_metadata(file_path)
    except Exception as exc:
        lines.append(f"  ⚠ Could not read metadata: {exc}")

    lines.append(_sep)
    output = "\n".join(lines)

    # Emit via logger AND print so interactive users see it immediately
    logger.info("Metadata:\n%s", output)
    print(output)


# ── Metadata helpers (format-specific) ───────────────────────────────────────

def _netcdf_metadata(file_path: Path) -> list:
    import xarray as xr  # type: ignore
    ds = xr.open_dataset(file_path, engine="netcdf4")
    da = _autodetect_variable(ds, file_path)
    arr = da.squeeze().values.astype(np.float32)
    info = [
        f"  Variable  : {da.name}",
        f"  Shape     : {arr.shape}",
        f"  Dtype     : {arr.dtype}",
        f"  Min / Max : {np.nanmin(arr):.4f} / {np.nanmax(arr):.4f}",
        f"  NaN count : {int(np.isnan(arr).sum())}",
    ]
    # Include global attributes if present
    if ds.attrs:
        for key in ("satellite_name", "sensor", "date_time_of_first_observation"):
            if key in ds.attrs:
                info.append(f"  {key:<10}: {ds.attrs[key]}")
    ds.close()
    return info


def _hdf5_metadata(file_path: Path) -> list:
    import h5py  # type: ignore
    with h5py.File(file_path, "r") as f:
        key = _find_hdf5_swir_key(f, file_path)
        ds = f[key]
        arr = ds[()].astype(np.float32).squeeze()
        info = [
            f"  Dataset   : {key}",
            f"  Shape     : {arr.shape}",
            f"  Dtype     : {arr.dtype}",
            f"  Min / Max : {float(np.nanmin(arr)):.4f} / {float(np.nanmax(arr)):.4f}",
            f"  NaN count : {int(np.isnan(arr).sum())}",
        ]
        # Surface top-level HDF5 attributes (INSAT often stores orbit info here)
        for attr_key, attr_val in f.attrs.items():
            info.append(f"  {attr_key:<10}: {attr_val}")
    return info


def _geotiff_metadata(file_path: Path) -> list:
    import rasterio  # type: ignore
    with rasterio.open(file_path) as src:
        arr = src.read(1).astype(np.float32)
        info = [
            f"  Bands     : {src.count}",
            f"  Shape     : ({src.height}, {src.width})",
            f"  Dtype     : {arr.dtype}",
            f"  Min / Max : {float(np.nanmin(arr)):.4f} / {float(np.nanmax(arr)):.4f}",
            f"  NaN count : {int(np.isnan(arr).sum())}",
            f"  CRS       : {src.crs}",
            f"  Transform : {src.transform}",
        ]
    return info


# =============================================================================
# Visualization utility
# =============================================================================

def visualize_image(
    image_array: np.ndarray,
    title: str = "INSAT-3DR SWIR Band",
    cmap: str = "gray",
    colorbar: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (8, 6),
) -> None:
    """
    Display or save a 2-D SWIR image using Matplotlib.

    The plot uses a grayscale colormap by default (appropriate for single-band
    radiance imagery).  Pass ``cmap='inferno'`` for a false-colour view that
    highlights thermal variation commonly seen in SWIR data.

    Args:
        image_array: 2-D float32 array (typically normalised to [0, 1]).
        title:       Figure title string.
        cmap:        Matplotlib colormap name (default: ``'gray'``).
        colorbar:    Whether to add a colorbar (default: True).
        save_path:   If given, save the figure to this path instead of
                     calling ``plt.show()``.
        figsize:     Figure size as ``(width, height)`` in inches.

    Raises:
        ValueError: If ``image_array`` is not 2-D.

    Example:
        >>> visualize_image(image, title="INSAT-3DR SWIR", cmap="inferno")
    """
    if image_array.ndim != 2:
        raise ValueError(
            f"visualize_image expects a 2-D array, got shape {image_array.shape}."
        )

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(image_array, cmap=cmap, interpolation="nearest",
                   vmin=0, vmax=1)

    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("Pixel (X)", fontsize=10)
    ax.set_ylabel("Pixel (Y)", fontsize=10)

    if colorbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Normalised Radiance", fontsize=9)

    # ── Overlay basic stats as a text box ────────────────────────────────
    stats = (
        f"Shape: {image_array.shape[0]}×{image_array.shape[1]}\n"
        f"Min:   {image_array.min():.4f}\n"
        f"Max:   {image_array.max():.4f}\n"
        f"Mean:  {image_array.mean():.4f}"
    )
    ax.text(
        0.02, 0.98, stats,
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7),
    )

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved visualisation → %s", save_path)
        plt.close(fig)
    else:
        plt.show()


# =============================================================================
# Internal helpers
# =============================================================================

def _assert_file_exists(file_path: Path) -> None:
    """Raise FileNotFoundError with a helpful message if file is missing."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}\n"
            "Check that the path is correct and the file has been downloaded."
        )


def _autodetect_variable(ds, file_path: Path):
    """
    Auto-detect the SWIR variable in an xarray Dataset.

    Searches for common INSAT-3DR SWIR variable names (case-insensitive).

    Args:
        ds:        Open xarray Dataset.
        file_path: Path (used only for error message).

    Returns:
        xarray DataArray for the detected SWIR variable.

    Raises:
        ValueError: If no known SWIR variable is found.
    """
    available = list(ds.data_vars)
    _swir_keywords = ["swir", "img_swir", "swir_counts", "band_swir"]

    for var in available:
        if any(kw in var.lower() for kw in _swir_keywords):
            logger.info("Auto-detected SWIR variable: '%s'", var)
            return ds[var]

    raise ValueError(
        f"Could not auto-detect SWIR variable in {file_path.name}. "
        f"Available variables: {available}. "
        "Pass `variable='<name>'` explicitly."
    )


def _find_hdf5_swir_key(f, file_path: Path) -> str:
    """
    Search an open h5py.File for a known INSAT-3DR SWIR dataset key.

    Args:
        f:         Open h5py.File object.
        file_path: Path (used only for error message).

    Returns:
        The first matching HDF5 dataset path string.

    Raises:
        KeyError: If no known SWIR key is found.
    """
    # First: try well-known keys directly
    for key in _INSAT_HDF5_SWIR_KEYS:
        if key in f:
            logger.info("Found SWIR dataset at key: '%s'", key)
            return key

    # Fallback: walk all datasets and look for 'swir' in the name
    found = []

    def _visitor(name, obj):
        import h5py  # type: ignore
        if isinstance(obj, h5py.Dataset) and "swir" in name.lower():
            found.append(name)

    f.visititems(_visitor)

    if found:
        logger.info("Auto-detected SWIR dataset: '%s'", found[0])
        return found[0]

    raise KeyError(
        f"No SWIR dataset found in {file_path.name}. "
        f"Top-level keys: {list(f.keys())}. "
        f"Pass `dataset_key='<path>'` explicitly."
    )


# =============================================================================
# Example usage (run as script)
# =============================================================================

if __name__ == "__main__":
    """
    Example usage — demonstrates the full pipeline.

    Run:
        python -m src.data.data_loader

    Replace FILE_PATH with an actual INSAT-3DR SWIR file.
    """
    import sys
    from src.utils.logger import get_logger

    log = get_logger(__name__, level=logging.DEBUG)

    # ── Provide a file path via CLI or edit here ───────────────────────────
    if len(sys.argv) < 2:
        print(
            "\nUsage:  python -m src.data.data_loader <path/to/swir_file>\n"
            "Supported formats: .nc, .h5, .he5, .tif, .tiff\n"
        )
        sys.exit(0)

    FILE_PATH = sys.argv[1]

    # ── Step 1: Print metadata ─────────────────────────────────────────────
    print("\n[1/3] Reading metadata ...")
    print_metadata(FILE_PATH)

    # ── Step 2: Load and preprocess ───────────────────────────────────────
    print("\n[2/3] Loading and preprocessing SWIR band ...")
    image = load_swir(
        FILE_PATH,
        # variable="IMG_SWIR",   # Uncomment for NetCDF if auto-detect fails
        # dataset_key="IMG_SWIR",# Uncomment for HDF5  if auto-detect fails
        normalize=True,
    )

    print(f"       Loaded array — shape: {image.shape}, "
          f"dtype: {image.dtype}, "
          f"range: [{image.min():.4f}, {image.max():.4f}]")

    # ── Optional: resize for quick experiments ─────────────────────────────
    # small = resize_image(image, target_size=(512, 512))
    # print(f"       Resized → {small.shape}")

    # ── Step 3: Visualise ─────────────────────────────────────────────────
    print("\n[3/3] Visualising ...")
    visualize_image(
        image,
        title=f"INSAT-3DR SWIR — {Path(FILE_PATH).name}",
        cmap="gray",
        # save_path="outputs/results/swir_preview.png",  # uncomment to save
    )
