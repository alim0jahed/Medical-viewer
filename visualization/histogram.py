"""
visualization/histogram.py
===========================
Histogram computation for CT slices and volumes.

Provides pure-NumPy histogram computation (no Qt dependency) so results
can be used by both the UI panel and unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from core.logger import get_logger

log = get_logger(__name__)


@dataclass
class HistogramData:
    """Result of a histogram computation."""

    counts: np.ndarray          # shape (n_bins,), dtype int64
    bin_edges: np.ndarray       # shape (n_bins + 1,), dtype float32
    bin_centres: np.ndarray     # shape (n_bins,), dtype float32

    # Statistics
    mean: float = 0.0
    std: float = 0.0
    median: float = 0.0
    minimum: float = 0.0
    maximum: float = 0.0
    total_pixels: int = 0
    non_air_pixels: int = 0     # pixels with HU > -900 (excludes air)

    @property
    def peak_hu(self) -> float:
        """HU value at the histogram peak."""
        return float(self.bin_centres[int(np.argmax(self.counts))])


def compute_histogram(
    image: np.ndarray,
    n_bins: int = 256,
    hu_range: tuple[float, float] = (-1024.0, 3072.0),
    mask: Optional[np.ndarray] = None,
) -> HistogramData:
    """
    Compute a HU histogram from a 2-D or 3-D array.

    Parameters
    ----------
    image    : float32 HU array (2-D slice or 3-D volume).
    n_bins   : Number of histogram bins.
    hu_range : (min_hu, max_hu) range to bin.
    mask     : Optional boolean array of same shape; only masked pixels used.

    Returns
    -------
    HistogramData
    """
    flat = image.ravel().astype(np.float32)
    if mask is not None:
        flat = flat[mask.ravel().astype(bool)]

    # Remove extreme outliers common in DICOM padding
    flat = flat[(flat >= hu_range[0]) & (flat <= hu_range[1])]

    counts, edges = np.histogram(flat, bins=n_bins, range=hu_range)
    centres = ((edges[:-1] + edges[1:]) / 2.0).astype(np.float32)

    non_air = flat[flat > -900]

    return HistogramData(
        counts=counts.astype(np.int64),
        bin_edges=edges.astype(np.float32),
        bin_centres=centres,
        mean=float(flat.mean()) if flat.size else 0.0,
        std=float(flat.std()) if flat.size else 0.0,
        median=float(np.median(flat)) if flat.size else 0.0,
        minimum=float(flat.min()) if flat.size else 0.0,
        maximum=float(flat.max()) if flat.size else 0.0,
        total_pixels=int(flat.size),
        non_air_pixels=int(non_air.size),
    )


def compute_roi_histogram(
    image: np.ndarray,
    r1: int, c1: int, r2: int, c2: int,
    n_bins: int = 128,
) -> HistogramData:
    """Compute histogram for a rectangular ROI."""
    roi = image[
        max(0, r1): min(image.shape[0], r2),
        max(0, c1): min(image.shape[1], c2),
    ]
    return compute_histogram(roi, n_bins=n_bins)
