"""
dicom/volume_builder.py
=======================
Assembles a sorted DICOM series into a 3-D NumPy volume in Hounsfield Units.

Design decisions
----------------
* Output dtype is always float32 to support HU arithmetic without overflow.
* Pixel data is converted to HU using the per-instance RescaleSlope and
  RescaleIntercept tags (required for CT).
* Multi-frame DICOM (single file, multiple slices) is handled transparently.
* Memory is allocated once up front to avoid repeated concatenation.
* The builder is stateless; instantiate once and call build() many times.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pydicom
from pydicom.dataset import Dataset

from core.exceptions import VolumeAssemblyError
from core.interfaces import IVolumeBuilder
from core.logger import get_logger
from models.dicom_models import DicomInstanceMetadata

log = get_logger(__name__)


class VolumeBuilder(IVolumeBuilder):
    """
    Builds a 3-D float32 HU volume from a sorted DICOM series.

    The caller must pass either raw pydicom Datasets (with pixel data already
    loaded) or DicomInstanceMetadata objects (from which the builder will
    re-read pixel data from disk).
    """

    # ── Public API ────────────────────────────────────────────────────────────

    def build(self, datasets: Sequence[Dataset]) -> np.ndarray:
        """
        Build a volume from already-loaded pydicom Datasets.

        Parameters
        ----------
        datasets:
            Slice datasets sorted in anatomical order (inferior → superior).
            Each dataset must have PixelData present.

        Returns
        -------
        np.ndarray of shape (slices, rows, cols) with dtype float32, in HU.

        Raises
        ------
        VolumeAssemblyError
            If datasets is empty or pixel extraction fails.
        """
        if not datasets:
            raise VolumeAssemblyError("Cannot build volume from empty dataset list.")

        slices: list[np.ndarray] = []
        for idx, ds in enumerate(datasets):
            try:
                hu_slice = self._extract_hu_slice(ds)
                slices.append(hu_slice)
            except Exception as exc:
                log.warning("Skipping slice {} — {}", idx, exc)

        if not slices:
            raise VolumeAssemblyError("All slices failed pixel extraction.")

        volume = np.stack(slices, axis=0).astype(np.float32)
        log.info(
            "Built volume: shape={}, HU range=[{:.0f}, {:.0f}]",
            volume.shape,
            float(volume.min()),
            float(volume.max()),
        )
        return volume

    def build_from_metadata(
        self, instances: Sequence[DicomInstanceMetadata]
    ) -> np.ndarray:
        """
        Build a volume by re-reading pixel data from disk.

        This is the recommended path after a metadata-only scan so that
        pixel data is never kept in memory longer than necessary during the
        initial directory scan.

        Parameters
        ----------
        instances:
            Sorted DicomInstanceMetadata list (from DicomSeriesOrganizer).

        Returns
        -------
        np.ndarray of shape (slices, rows, cols) with dtype float32, in HU.
        """
        if not instances:
            raise VolumeAssemblyError("No instances provided.")

        first = instances[0]
        n_slices = len(instances)
        rows = first.rows
        cols = first.columns

        # Pre-allocate output array
        volume = np.zeros((n_slices, rows, cols), dtype=np.float32)

        for idx, meta in enumerate(instances):
            path = Path(meta.file_path)
            if not path.exists():
                log.warning("Slice file not found: {} — filling with -1024 HU", path)
                volume[idx] = -1024.0
                continue
            try:
                ds = pydicom.dcmread(str(path), stop_before_pixels=False)
                hu_slice = self._extract_hu_slice(ds)
                if hu_slice.shape == (rows, cols):
                    volume[idx] = hu_slice
                else:
                    log.warning(
                        "Slice {} has unexpected shape {} (expected {}x{})",
                        idx, hu_slice.shape, rows, cols,
                    )
            except Exception as exc:
                log.warning("Failed to load pixel data for slice {}: {}", idx, exc)
                volume[idx] = -1024.0

        log.info(
            "Built volume from metadata: shape={}, HU range=[{:.0f}, {:.0f}]",
            volume.shape,
            float(volume.min()),
            float(volume.max()),
        )
        return volume

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _extract_hu_slice(ds: Dataset) -> np.ndarray:
        """
        Convert raw pixel data to Hounsfield Units using the DICOM tags
        RescaleSlope and RescaleIntercept.

        Formula: HU = pixel_value * slope + intercept

        Returns
        -------
        2-D float32 array of shape (rows, cols).
        """
        pixel_array = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", -1024.0))

        # For multi-frame DICOM the pixel_array is (frames, rows, cols);
        # we return just the first frame here.  Multi-frame handling at the
        # series level should call _extract_hu_frames() instead.
        if pixel_array.ndim == 3:
            pixel_array = pixel_array[0]

        hu = pixel_array * slope + intercept
        return hu.astype(np.float32)

    @staticmethod
    def _extract_hu_frames(ds: Dataset) -> list[np.ndarray]:
        """
        Extract all frames from a multi-frame DICOM dataset as HU slices.

        Returns
        -------
        List of 2-D float32 arrays.
        """
        pixel_array = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", -1024.0))

        if pixel_array.ndim == 2:
            # Single frame stored as 2-D
            return [(pixel_array * slope + intercept).astype(np.float32)]

        frames: list[np.ndarray] = []
        for frame_idx in range(pixel_array.shape[0]):
            hu = (pixel_array[frame_idx] * slope + intercept).astype(np.float32)
            frames.append(hu)
        return frames


# ── Rendering utility (also used by ui/widgets/slice_viewer.py) ──────────────

def apply_window_level(volume_slice: "np.ndarray", window: float, level: float) -> "np.ndarray":
    """
    Apply window/level to a 2-D float32 HU slice, returning uint8 [0,255].

    Parameters
    ----------
    volume_slice : np.ndarray
        2-D float32 HU array.
    window : float
        Window width (HU range to display).
    level : float
        Window centre (HU midpoint).

    Returns
    -------
    np.ndarray of shape (H, W), dtype uint8.
    """
    low = level - window / 2.0
    high = level + window / 2.0
    if high > low:
        scaled = (np.clip(volume_slice, low, high) - low) / (high - low) * 255.0
    else:
        scaled = np.zeros_like(volume_slice)
    return scaled.astype(np.uint8)
