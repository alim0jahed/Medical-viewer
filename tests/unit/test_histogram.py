"""
tests/unit/test_histogram.py
==============================
Unit tests for Phase 10 — Histogram computation.
"""

from __future__ import annotations

import numpy as np
import pytest

from visualization.histogram import (
    HistogramData,
    compute_histogram,
    compute_roi_histogram,
)


@pytest.fixture
def ramp() -> np.ndarray:
    return np.linspace(-1024, 3072, 512 * 512, dtype=np.float32).reshape(512, 512)


@pytest.fixture
def uniform() -> np.ndarray:
    return np.full((64, 64), 40.0, dtype=np.float32)


@pytest.fixture
def mixed() -> np.ndarray:
    img = np.zeros((128, 128), dtype=np.float32)
    img[:64, :] = -500.0   # air-like
    img[64:, :] = 60.0     # soft tissue
    return img


class TestComputeHistogram:
    def test_output_type(self, ramp):
        h = compute_histogram(ramp)
        assert isinstance(h, HistogramData)

    def test_bin_counts_shape(self, ramp):
        h = compute_histogram(ramp, n_bins=256)
        assert h.counts.shape == (256,)
        assert h.bin_edges.shape == (257,)
        assert h.bin_centres.shape == (256,)

    def test_total_pixels_matches(self, ramp):
        h = compute_histogram(ramp, n_bins=256, hu_range=(-1024, 3072))
        assert h.total_pixels == ramp.size

    def test_mean_close_to_expected(self, uniform):
        h = compute_histogram(uniform)
        assert h.mean == pytest.approx(40.0, abs=1.0)

    def test_std_near_zero_for_uniform(self, uniform):
        h = compute_histogram(uniform)
        assert h.std == pytest.approx(0.0, abs=1.0)

    def test_min_max_correct(self, mixed):
        h = compute_histogram(mixed)
        assert h.minimum == pytest.approx(-500.0, abs=5.0)
        assert h.maximum == pytest.approx(60.0, abs=5.0)

    def test_median_computed(self, ramp):
        h = compute_histogram(ramp)
        expected_median = float(np.median(ramp[(ramp >= -1024) & (ramp <= 3072)]))
        assert h.median == pytest.approx(expected_median, rel=0.05)

    def test_peak_hu_in_range(self, ramp):
        h = compute_histogram(ramp)
        assert h.bin_edges[0] <= h.peak_hu <= h.bin_edges[-1]

    def test_non_air_pixels_excludes_below_minus_900(self, mixed):
        h = compute_histogram(mixed)
        # Air-like pixels (HU=-500) are above -900 so they ARE counted
        assert h.non_air_pixels > 0

    def test_mask_applied(self, mixed):
        mask = np.zeros_like(mixed, dtype=bool)
        mask[64:, :] = True   # only soft tissue region
        h = compute_histogram(mixed, mask=mask)
        assert h.mean == pytest.approx(60.0, abs=1.0)

    def test_custom_bin_count(self, ramp):
        h = compute_histogram(ramp, n_bins=512)
        assert len(h.counts) == 512

    def test_counts_dtype_int64(self, ramp):
        h = compute_histogram(ramp)
        assert h.counts.dtype == np.int64

    def test_bin_centres_dtype_float32(self, ramp):
        h = compute_histogram(ramp)
        assert h.bin_centres.dtype == np.float32

    def test_all_bins_non_negative(self, ramp):
        h = compute_histogram(ramp)
        assert (h.counts >= 0).all()

    def test_hu_range_filtering(self):
        # All values outside the hu_range should be excluded
        img = np.array([[-5000.0, 0.0, 5000.0]], dtype=np.float32)
        h = compute_histogram(img, hu_range=(-1024, 3072))
        assert h.total_pixels == 1   # only 0.0 is within range


class TestComputeROIHistogram:
    def test_roi_mean(self, mixed):
        # ROI entirely in soft-tissue region
        h = compute_roi_histogram(mixed, r1=64, c1=0, r2=128, c2=128)
        assert h.mean == pytest.approx(60.0, abs=1.0)

    def test_roi_clamped_to_image_bounds(self, mixed):
        # r2 and c2 exceed image dimensions — should clamp, not crash
        h = compute_roi_histogram(mixed, r1=0, c1=0, r2=9999, c2=9999)
        assert h.total_pixels == mixed.size

    def test_roi_output_type(self, mixed):
        h = compute_roi_histogram(mixed, r1=0, c1=0, r2=10, c2=10)
        assert isinstance(h, HistogramData)

    def test_roi_custom_bins(self, mixed):
        h = compute_roi_histogram(mixed, r1=0, c1=0, r2=64, c2=64, n_bins=64)
        assert len(h.counts) == 64
