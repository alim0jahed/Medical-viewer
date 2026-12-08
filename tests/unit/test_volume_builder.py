"""tests/unit/test_volume_builder.py — VolumeBuilder tests with proper mocking."""

from __future__ import annotations
from unittest.mock import patch, PropertyMock
import numpy as np
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from dicom.volume_builder import VolumeBuilder, apply_window_level
from core.exceptions import VolumeAssemblyError


def _make_dataset_with_pixels(rows=16, cols=16, pixel_value=1024,
                               slope=1.0, intercept=-1024.0) -> Dataset:
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.RescaleSlope = slope
    ds.RescaleIntercept = intercept
    ds.Rows = rows
    ds.Columns = cols
    ds._test_pixels = np.full((rows, cols), pixel_value, dtype=np.uint16)
    return ds


class TestVolumeBuilder:
    def test_build_correct_shape(self):
        builder = VolumeBuilder()
        datasets = [_make_dataset_with_pixels() for _ in range(5)]
        pixels = np.full((16, 16), 1024, dtype=np.uint16)
        with patch.object(Dataset, 'pixel_array', new_callable=PropertyMock, return_value=pixels):
            volume = builder.build(datasets)
        assert volume.shape == (5, 16, 16)
        assert volume.dtype == np.float32

    def test_build_empty_raises(self):
        with pytest.raises(VolumeAssemblyError):
            VolumeBuilder().build([])

    def test_hu_conversion(self):
        """pixel 1024 * slope 1.0 + intercept -1024.0 = 0 HU."""
        builder = VolumeBuilder()
        datasets = [_make_dataset_with_pixels(pixel_value=1024, slope=1.0, intercept=-1024.0)
                    for _ in range(3)]
        pixels = np.full((16, 16), 1024, dtype=np.uint16)
        with patch.object(Dataset, 'pixel_array', new_callable=PropertyMock, return_value=pixels):
            volume = builder.build(datasets)
        assert np.allclose(volume, 0.0)

    def test_custom_hu_values(self):
        """pixel 2024 * slope 1.0 + intercept -1024.0 = 1000 HU (bone)."""
        builder = VolumeBuilder()
        datasets = [_make_dataset_with_pixels(pixel_value=2024, slope=1.0, intercept=-1024.0)]
        pixels = np.full((16, 16), 2024, dtype=np.uint16)
        with patch.object(Dataset, 'pixel_array', new_callable=PropertyMock, return_value=pixels):
            volume = builder.build(datasets)
        assert np.allclose(volume, 1000.0)


class TestApplyWindowLevel:
    def test_output_dtype(self):
        arr = np.array([[-1000, 0, 1000]], dtype=np.float32)
        result = apply_window_level(arr, window=2000, level=0)
        assert result.dtype == np.uint8

    def test_clipping_below(self):
        arr = np.array([[-2000.0]], dtype=np.float32)
        assert apply_window_level(arr, window=400, level=40)[0, 0] == 0

    def test_clipping_above(self):
        arr = np.array([[5000.0]], dtype=np.float32)
        assert apply_window_level(arr, window=400, level=40)[0, 0] == 255

    def test_zero_window_no_crash(self):
        arr = np.ones((4, 4), dtype=np.float32)
        result = apply_window_level(arr, window=0, level=0)
        assert result.shape == (4, 4)

    def test_full_range(self):
        arr = np.linspace(-1000, 1000, 100).reshape(10, 10).astype(np.float32)
        result = apply_window_level(arr, window=2000, level=0)
        assert int(result.min()) == 0
        assert int(result.max()) == 255
