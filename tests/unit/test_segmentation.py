"""
tests/unit/test_segmentation.py
================================
Unit tests for Phase 9 — Segmentation Algorithms and MaskStore.
"""

from __future__ import annotations

import numpy as np
import pytest

from segmentation.algorithms import (
    ConnectedComponentsSegmentation,
    MorphologicalCleanup,
    ThresholdSegmentation,
    RegionGrowingSegmentation,
    WatershedSegmentation,
)
from segmentation.mask_store import MaskStore, LabelInfo
from core.exceptions import InvalidLabelError, SegmentationError


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def phantom_2d() -> np.ndarray:
    """128×128 float32 slice with two distinct regions."""
    img = np.full((128, 128), -1000.0, dtype=np.float32)
    img[20:60, 20:60]  = 50.0    # soft tissue block A
    img[70:110, 70:110] = 700.0   # bone block B
    return img


@pytest.fixture
def phantom_3d() -> np.ndarray:
    """10×64×64 float32 volume with a central sphere."""
    vol = np.full((10, 64, 64), -500.0, dtype=np.float32)
    vol[3:7, 24:40, 24:40] = 200.0   # inner cuboid
    return vol


@pytest.fixture
def binary_2d() -> np.ndarray:
    """64×64 binary image: bright square at centre."""
    img = np.zeros((64, 64), dtype=np.float32)
    img[20:44, 20:44] = 1.0
    return img


# ── ThresholdSegmentation ─────────────────────────────────────────────────────

class TestThresholdSegmentation:
    def test_output_dtype_uint8(self, phantom_2d):
        mask = ThresholdSegmentation().segment(phantom_2d, low=-200, high=400)
        assert mask.dtype == np.uint8

    def test_soft_tissue_labelled(self, phantom_2d):
        mask = ThresholdSegmentation().segment(phantom_2d, low=0, high=200)
        # Soft-tissue region (HU=50) should be inside the mask
        assert mask[40, 40] == 1

    def test_bone_excluded(self, phantom_2d):
        mask = ThresholdSegmentation().segment(phantom_2d, low=0, high=200)
        # Bone region (HU=700) should be excluded
        assert mask[90, 90] == 0

    def test_all_background_when_no_match(self, phantom_2d):
        mask = ThresholdSegmentation().segment(phantom_2d, low=5000, high=6000)
        assert mask.sum() == 0

    def test_all_foreground_wide_range(self, phantom_2d):
        mask = ThresholdSegmentation().segment(phantom_2d, low=-2000, high=4000)
        assert mask.sum() == phantom_2d.size

    def test_3d_volume(self, phantom_3d):
        mask = ThresholdSegmentation().segment(phantom_3d, low=100, high=500)
        assert mask.shape == phantom_3d.shape
        assert mask[5, 30, 30] == 1    # inside cuboid
        assert mask[0, 0, 0]   == 0    # background


# ── RegionGrowingSegmentation ─────────────────────────────────────────────────

class TestRegionGrowingSegmentation:
    def test_grows_within_tolerance(self, phantom_2d):
        # Seed inside soft-tissue region (HU≈50), tolerance 100
        mask = RegionGrowingSegmentation().segment(
            phantom_2d, seed=(40, 40), tolerance=100.0
        )
        # Most of the soft-tissue square should be covered
        roi = mask[20:60, 20:60]
        assert roi.sum() > 100

    def test_does_not_cross_large_hu_gap(self, phantom_2d):
        # Seed in soft tissue; bone is ~650 HU away — should not reach it
        mask = RegionGrowingSegmentation().segment(
            phantom_2d, seed=(40, 40), tolerance=100.0
        )
        assert mask[90, 90] == 0    # bone pixel should not be reached

    def test_output_dtype(self, phantom_2d):
        mask = RegionGrowingSegmentation().segment(phantom_2d, seed=(40,40))
        assert mask.dtype == np.uint8

    def test_max_voxels_respected(self, phantom_3d):
        mask = RegionGrowingSegmentation().segment(
            phantom_3d, seed=(5,30,30), tolerance=1000.0, max_voxels=50
        )
        assert mask.sum() <= 50

    def test_invalid_dim_raises(self):
        vol_4d = np.zeros((2,2,2,2), dtype=np.float32)
        with pytest.raises(SegmentationError):
            RegionGrowingSegmentation().segment(vol_4d, seed=(0,0,0,0))


# ── WatershedSegmentation ─────────────────────────────────────────────────────

class TestWatershedSegmentation:
    def test_output_dtype(self, binary_2d):
        mask = WatershedSegmentation().segment(binary_2d * 100, threshold=50.0)
        assert mask.dtype == np.uint8

    def test_output_shape(self, phantom_2d):
        mask = WatershedSegmentation().segment(phantom_2d, threshold=0.0)
        assert mask.shape == phantom_2d.shape

    def test_at_least_one_segment(self, phantom_2d):
        mask = WatershedSegmentation().segment(phantom_2d, threshold=0.0)
        assert mask.max() >= 1

    def test_3d_input_raises(self, phantom_3d):
        with pytest.raises(SegmentationError):
            WatershedSegmentation().segment(phantom_3d)


# ── ConnectedComponentsSegmentation ──────────────────────────────────────────

class TestConnectedComponentsSegmentation:
    def test_two_blobs_detected(self, phantom_2d):
        mask = ConnectedComponentsSegmentation().segment(
            phantom_2d, threshold=0.0, min_size=10
        )
        # Should find at least 2 components (soft tissue + bone)
        assert mask.max() >= 2

    def test_small_blobs_filtered(self):
        # Single isolated pixel → below min_size → removed
        img = np.zeros((50, 50), dtype=np.float32)
        img[10, 10] = 500.0
        img[40, 40] = 500.0
        mask = ConnectedComponentsSegmentation().segment(
            img, threshold=0.0, min_size=5
        )
        # Both isolated pixels are smaller than min_size=5 → all removed
        assert mask.sum() == 0

    def test_output_dtype(self, phantom_2d):
        mask = ConnectedComponentsSegmentation().segment(phantom_2d)
        assert mask.dtype == np.uint8

    def test_3d_input_raises(self, phantom_3d):
        with pytest.raises(SegmentationError):
            ConnectedComponentsSegmentation().segment(phantom_3d)


# ── MorphologicalCleanup ──────────────────────────────────────────────────────

class TestMorphologicalCleanup:
    def test_output_shape(self, binary_2d):
        result = MorphologicalCleanup().segment(binary_2d)
        assert result.shape == binary_2d.shape

    def test_output_dtype(self, binary_2d):
        result = MorphologicalCleanup().segment(binary_2d)
        assert result.dtype == np.uint8

    def test_isolated_pixel_removed(self):
        img = np.zeros((20, 20), dtype=np.float32)
        img[10, 10] = 1.0   # isolated pixel → should be removed by opening
        result = MorphologicalCleanup().segment(img, open_radius=2, close_radius=1)
        assert result[10, 10] == 0

    def test_solid_square_preserved(self, binary_2d):
        # Large solid square should survive cleanup
        result = MorphologicalCleanup().segment(binary_2d, open_radius=1, close_radius=1)
        assert result[32, 32] == 1

    def test_3d_raises(self, phantom_3d):
        with pytest.raises(SegmentationError):
            MorphologicalCleanup().segment(phantom_3d)


# ── MaskStore ─────────────────────────────────────────────────────────────────

class TestMaskStore:
    @pytest.fixture
    def store(self) -> MaskStore:
        s = MaskStore()
        s.set_shape(64, 64)
        return s

    def test_empty_mask_all_zeros(self, store):
        mask = store.get_mask(0)
        assert mask.shape == (64, 64)
        assert mask.sum() == 0

    def test_set_mask_writes_label(self, store, binary_2d):
        binary = (binary_2d > 0).astype(np.uint8)
        store.set_mask(0, binary, label_id=1)
        mask = store.get_mask(0)
        assert mask[32, 32] == 1
        assert mask[0, 0] == 0

    def test_set_mask_replaces_old_label(self, store, binary_2d):
        binary = (binary_2d > 0).astype(np.uint8)
        store.set_mask(0, binary, label_id=1)
        # Replace label 1 with a different region
        new_binary = np.zeros((64, 64), dtype=np.uint8)
        new_binary[0:10, 0:10] = 1
        store.set_mask(0, new_binary, label_id=1)
        mask = store.get_mask(0)
        assert mask[32, 32] == 0    # old region cleared
        assert mask[5, 5] == 1      # new region set

    def test_paint_brush(self, store):
        store.active_label = 2
        store.paint(slice_index=0, row=32, col=32, radius=5)
        mask = store.get_mask(0)
        assert mask[32, 32] == 2

    def test_paint_erase(self, store, binary_2d):
        binary = (binary_2d > 0).astype(np.uint8)
        store.set_mask(0, binary, label_id=1)
        store.paint(slice_index=0, row=32, col=32, radius=3, erase=True)
        assert store.get_mask(0)[32, 32] == 0

    def test_clear_slice(self, store, binary_2d):
        binary = (binary_2d > 0).astype(np.uint8)
        store.set_mask(0, binary, label_id=1)
        store.clear_slice(0)
        assert store.get_mask(0).sum() == 0

    def test_clear_all(self, store, binary_2d):
        binary = (binary_2d > 0).astype(np.uint8)
        store.set_mask(0, binary, label_id=1)
        store.set_mask(5, binary, label_id=2)
        store.clear_all()
        assert store.get_mask(0).sum() == 0
        assert store.get_mask(5).sum() == 0

    def test_invalid_label_raises(self, store, binary_2d):
        binary = (binary_2d > 0).astype(np.uint8)
        with pytest.raises(InvalidLabelError):
            store.set_mask(0, binary, label_id=99)

    def test_active_label_property(self, store):
        store.active_label = 3
        assert store.active_label == 3

    def test_active_label_out_of_range(self, store):
        with pytest.raises(InvalidLabelError):
            store.active_label = 0

    def test_overlay_no_mask_returns_original(self, store):
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        result = store.overlay_on_slice(rgb, slice_index=99)
        assert np.array_equal(result, rgb)

    def test_overlay_colours_pixels(self, store, binary_2d):
        binary = (binary_2d > 0).astype(np.uint8)
        store.set_mask(0, binary, label_id=1)
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        result = store.overlay_on_slice(rgb, slice_index=0)
        # Label 1 colour has a red component; the overlay should colour those pixels
        assert result[32, 32, 0] > 0 or result[32, 32, 1] > 0 or result[32, 32, 2] > 0

    def test_label_metadata(self, store):
        store.set_label_name(1, "Liver")
        assert store.get_label_info(1).name == "Liver"

    def test_label_visibility_toggle(self, store, binary_2d):
        binary = (binary_2d > 0).astype(np.uint8)
        store.set_mask(0, binary, label_id=1)
        store.set_label_visible(1, False)
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        result = store.overlay_on_slice(rgb, slice_index=0)
        # Hidden label should not change any pixels
        assert np.array_equal(result, rgb)

    def test_shape_not_set_raises(self):
        s = MaskStore()
        with pytest.raises(RuntimeError):
            s.get_mask(0)
