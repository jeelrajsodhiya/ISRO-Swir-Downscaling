"""
tests/test_data_loader.py
--------------------------
Unit tests for src/data/data_loader.py

Tests use in-memory synthetic data (no real satellite files required).
Run with:  pytest tests/test_data_loader.py -v
"""

import io
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.data.data_loader import (
    detect_format,
    preprocess,
    resize_image,
    _minmax_normalize,
    _INSAT_FILL_VALUE_DN,
    _INSAT_FILL_VALUE_HIGH,
)


# =============================================================================
# detect_format
# =============================================================================

class TestDetectFormat:
    @pytest.mark.parametrize("ext,expected", [
        ("data.nc",   "netcdf"),
        ("data.nc4",  "netcdf"),
        ("data.h5",   "hdf5"),
        ("data.he5",  "hdf5"),
        ("data.hdf5", "hdf5"),
        ("data.tif",  "geotiff"),
        ("data.tiff", "geotiff"),
    ])
    def test_known_extensions(self, ext, expected):
        assert detect_format(ext) == expected

    def test_unsupported_raises_value_error(self):
        with pytest.raises(ValueError, match="Unsupported file extension"):
            detect_format("data.csv")

    def test_uppercase_extension_handled(self):
        # Extension matching is case-insensitive
        assert detect_format("data.TIF") == "geotiff"
        assert detect_format("data.NC")  == "netcdf"


# =============================================================================
# preprocess
# =============================================================================

class TestPreprocess:
    def test_output_range_is_zero_to_one(self):
        arr = np.random.randint(1, 1000, size=(64, 64), dtype=np.uint16).astype(np.float32)
        result = preprocess(arr, normalize=True)
        assert result.min() >= 0.0 - 1e-6
        assert result.max() <= 1.0 + 1e-6

    def test_fill_values_are_replaced(self):
        arr = np.ones((32, 32), dtype=np.float32) * 500.0
        # Inject fill pixels
        arr[0, 0] = _INSAT_FILL_VALUE_DN    # 0
        arr[0, 1] = _INSAT_FILL_VALUE_HIGH  # 65535
        result = preprocess(arr, normalize=True)
        # No pixel should remain at normalised sentinel values
        assert not np.isnan(result).any(), "NaN survived preprocessing"

    def test_custom_fill_value_masked(self):
        arr = np.ones((16, 16), dtype=np.float32) * 300.0
        arr[5, 5] = -9999.0   # Custom fill value
        result = preprocess(arr, fill_value=-9999.0, normalize=True)
        assert not np.isnan(result).any()

    def test_negative_values_clipped_to_zero(self):
        arr = np.full((8, 8), -50.0, dtype=np.float32)
        arr[4, 4] = 100.0  # One valid pixel to avoid zero-range division
        result = preprocess(arr, normalize=True)
        assert result.min() >= 0.0

    def test_no_normalize_preserves_value_range(self):
        arr = np.full((8, 8), 500.0, dtype=np.float32)
        result = preprocess(arr, normalize=False)
        # After fill-masking and median fill, all 500s should survive
        assert result.max() <= 500.0 + 1.0

    def test_output_dtype_is_float32(self):
        arr = np.random.rand(16, 16).astype(np.float64)
        result = preprocess(arr.astype(np.float32))
        assert result.dtype == np.float32


# =============================================================================
# _minmax_normalize
# =============================================================================

class TestMinmaxNormalize:
    def test_normal_range(self):
        arr = np.array([0.0, 50.0, 100.0], dtype=np.float32)
        result = _minmax_normalize(arr)
        np.testing.assert_allclose(result, [0.0, 0.5, 1.0], atol=1e-6)

    def test_constant_image_returns_zeros(self):
        arr = np.full((4, 4), 42.0, dtype=np.float32)
        result = _minmax_normalize(arr)
        assert (result == 0.0).all()


# =============================================================================
# resize_image
# =============================================================================

class TestResizeImage:
    def test_output_shape_matches_target(self):
        arr = np.random.rand(128, 128).astype(np.float32)
        result = resize_image(arr, target_size=(64, 64))
        assert result.shape == (64, 64)

    def test_upsampling_works(self):
        arr = np.random.rand(32, 32).astype(np.float32)
        result = resize_image(arr, target_size=(128, 128))
        assert result.shape == (128, 128)

    def test_output_dtype_is_float32(self):
        arr = np.random.rand(16, 16).astype(np.float32)
        result = resize_image(arr, target_size=(8, 8))
        assert result.dtype == np.float32

    def test_raises_on_non_2d_array(self):
        arr = np.random.rand(3, 16, 16).astype(np.float32)
        with pytest.raises(ValueError, match="Expected 2-D array"):
            resize_image(arr, target_size=(8, 8))


# =============================================================================
# GeoTIFF round-trip (requires rasterio + tmp file)
# =============================================================================

class TestLoadGeoTIFF:
    def test_load_geotiff_round_trip(self, tmp_path):
        """Write a synthetic GeoTIFF and verify load_swir reads it correctly."""
        try:
            import rasterio
            from rasterio.transform import from_bounds
            from src.data.data_loader import load_swir
        except ImportError:
            pytest.skip("rasterio not installed")

        arr = np.random.randint(1, 1000, (64, 64), dtype=np.uint16).astype(np.float32)
        tif_path = tmp_path / "test_swir.tif"

        transform = from_bounds(0, 0, 1, 1, 64, 64)
        with rasterio.open(
            tif_path,
            "w",
            driver="GTiff",
            height=64,
            width=64,
            count=1,
            dtype="float32",
            transform=transform,
        ) as dst:
            dst.write(arr, 1)

        result = load_swir(str(tif_path), normalize=True)
        assert result.shape == (64, 64)
        assert result.dtype == np.float32
        assert 0.0 <= result.min() and result.max() <= 1.0


# =============================================================================
# HDF5 round-trip (requires h5py + tmp file)
# =============================================================================

class TestLoadHDF5:
    def test_load_hdf5_round_trip(self, tmp_path):
        """Write a synthetic HDF5 file and verify load_swir reads it correctly."""
        try:
            import h5py
            from src.data.data_loader import load_swir
        except ImportError:
            pytest.skip("h5py not installed")

        arr = np.random.randint(1, 1000, (64, 64), dtype=np.uint16).astype(np.float32)
        h5_path = tmp_path / "test_swir.h5"

        with h5py.File(h5_path, "w") as f:
            f.create_dataset("IMG_SWIR", data=arr)

        result = load_swir(str(h5_path), normalize=True)
        assert result.shape == (64, 64)
        assert result.dtype == np.float32
        assert 0.0 <= result.min() and result.max() <= 1.0


# =============================================================================
# Error handling
# =============================================================================

class TestErrorHandling:
    def test_missing_file_raises(self):
        from src.data.data_loader import load_swir
        with pytest.raises(FileNotFoundError):
            load_swir("nonexistent/path/swir.nc")

    def test_unsupported_format_raises(self, tmp_path):
        bad_file = tmp_path / "data.csv"
        bad_file.write_text("a,b,c")
        with pytest.raises(ValueError, match="Unsupported file extension"):
            detect_format(bad_file)
