"""
tests/unit/test_measurements.py
================================
Unit tests for Phase 8 — Measurement Tools and MeasurementManager.
"""

from __future__ import annotations

import math
import json
from pathlib import Path

import numpy as np
import pytest

from measurements.tools import (
    AngleTool,
    CircleROITool,
    DistanceTool,
    EllipseROITool,
    HUSamplerTool,
    MeasurementResult,
    PolygonROITool,
    RectROITool,
    classify_hu,
)
from measurements.manager import MeasurementManager
from core.exceptions import InsufficientPointsError
from core.events import EventBus, MeasurementAddedEvent, MeasurementRemovedEvent, event_bus


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def phantom_slice() -> np.ndarray:
    """128×128 float32 array with known HU regions."""
    img = np.full((128, 128), -1000.0, dtype=np.float32)   # air background
    img[40:88, 40:88] = 50.0    # soft-tissue square
    img[10:30, 10:30] = 700.0   # bone square
    return img


@pytest.fixture
def clean_manager() -> MeasurementManager:
    """Fresh MeasurementManager with a clean event bus."""
    event_bus.clear()
    return MeasurementManager()


# ── classify_hu ───────────────────────────────────────────────────────────────

class TestClassifyHU:
    def test_air(self):           assert classify_hu(-980.0) == "Air"
    def test_lung(self):          assert classify_hu(-800.0) == "Lung"
    def test_fat(self):           assert classify_hu(-300.0) == "Fat"
    def test_water(self):         assert classify_hu(0.0)    == "Water / Fluid"
    def test_soft_tissue(self):   assert classify_hu(60.0)   == "Soft Tissue"
    def test_bone_cancellous(self): assert classify_hu(300.0) == "Fibrous / Cartilage"
    def test_bone_cortical(self): assert classify_hu(800.0)  == "Bone (cancellous)"
    def test_dense_bone(self):    assert classify_hu(1500.0) == "Bone (cortical)"


# ── DistanceTool ──────────────────────────────────────────────────────────────

class TestDistanceTool:
    def test_zero_distance(self):
        result = DistanceTool().compute((0,0), (0,0))
        assert result.value == pytest.approx(0.0)
        assert result.unit == "mm"

    def test_horizontal_distance(self):
        # 10 pixels apart, 1 mm/px → 10 mm
        result = DistanceTool().compute((0,0), (0,10), row_spacing=1.0, col_spacing=1.0)
        assert result.value == pytest.approx(10.0)

    def test_diagonal_distance_unit_spacing(self):
        # 3-4-5 right triangle
        result = DistanceTool().compute((0,0), (3,4), row_spacing=1.0, col_spacing=1.0)
        assert result.value == pytest.approx(5.0, abs=0.01)

    def test_anisotropic_spacing(self):
        # 1 row apart with row_spacing=2.5 mm → 2.5 mm
        result = DistanceTool().compute((0,0), (1,0), row_spacing=2.5, col_spacing=1.0)
        assert result.value == pytest.approx(2.5)

    def test_result_has_extra_fields(self):
        result = DistanceTool().compute((0,0), (3,4))
        assert "dx_mm" in result.extra
        assert "dy_mm" in result.extra

    def test_result_name(self):
        result = DistanceTool().compute((0,0), (1,1))
        assert result.tool_name == "Distance"


# ── AngleTool ─────────────────────────────────────────────────────────────────

class TestAngleTool:
    def test_right_angle(self):
        # p1=(0,1) vertex=(0,0) p3=(1,0) → 90°
        result = AngleTool().compute((0,1), (0,0), (1,0))
        assert result.value == pytest.approx(90.0, abs=0.1)

    def test_straight_line_180(self):
        result = AngleTool().compute((0,-1), (0,0), (0,1))
        assert result.value == pytest.approx(180.0, abs=0.1)

    def test_zero_angle(self):
        result = AngleTool().compute((0,1), (0,0), (0,2))
        assert result.value == pytest.approx(0.0, abs=0.1)

    def test_45_degrees(self):
        result = AngleTool().compute((0,1), (0,0), (1,1))
        assert result.value == pytest.approx(45.0, abs=0.5)

    def test_unit(self):
        assert AngleTool().compute((1,0),(0,0),(0,1)).unit == "°"

    def test_degenerate_zero_vector(self):
        # vertex = p1 → should not raise
        result = AngleTool().compute((0,0), (0,0), (1,0))
        assert result.value == pytest.approx(0.0)


# ── RectROITool ───────────────────────────────────────────────────────────────

class TestRectROITool:
    def test_area_unit_spacing(self):
        # 10×20 px rectangle with 1mm/px → 200 mm²
        result = RectROITool().compute((0,0),(10,20), row_spacing=1.0, col_spacing=1.0)
        assert result.value == pytest.approx(200.0)
        assert result.unit == "mm²"

    def test_area_with_spacing(self):
        result = RectROITool().compute((0,0),(10,10), row_spacing=2.0, col_spacing=2.0)
        assert result.value == pytest.approx(400.0)

    def test_statistics_computed(self, phantom_slice):
        # ROI entirely inside the soft-tissue square
        result = RectROITool().compute(
            (42,42),(86,86), image=phantom_slice, row_spacing=1.0, col_spacing=1.0
        )
        assert "mean_hu" in result.extra
        assert result.extra["mean_hu"] == pytest.approx(50.0, abs=1.0)
        assert "tissue" in result.extra

    def test_point_order_independent(self):
        r1 = RectROITool().compute((0,0),(10,20))
        r2 = RectROITool().compute((10,20),(0,0))
        assert r1.value == pytest.approx(r2.value)


# ── EllipseROITool ────────────────────────────────────────────────────────────

class TestEllipseROITool:
    def test_circle_area(self):
        # Circle of radius 10 → π*100 ≈ 314.16 mm²
        result = EllipseROITool().compute(
            (0,0),(20,20), row_spacing=1.0, col_spacing=1.0
        )
        assert result.value == pytest.approx(math.pi * 100.0, rel=0.01)

    def test_semi_axes_in_extra(self):
        result = EllipseROITool().compute((0,0),(20,10))
        assert "semi_a_mm" in result.extra
        assert "semi_b_mm" in result.extra

    def test_statistics_on_image(self, phantom_slice):
        result = EllipseROITool().compute(
            (44,44),(84,84), image=phantom_slice
        )
        assert "mean_hu" in result.extra


# ── CircleROITool ─────────────────────────────────────────────────────────────

class TestCircleROITool:
    def test_radius_in_extra(self):
        result = CircleROITool().compute((50,50),(50,60))
        assert "radius_mm" in result.extra
        assert result.extra["radius_mm"] == pytest.approx(10.0)

    def test_area_formula(self):
        result = CircleROITool().compute((50,50),(50,60), row_spacing=1.0, col_spacing=1.0)
        assert result.value == pytest.approx(math.pi * 100.0, rel=0.01)


# ── PolygonROITool ────────────────────────────────────────────────────────────

class TestPolygonROITool:
    def test_square_area(self):
        # 10×10 square → 100 mm²
        pts = [(0,0),(0,10),(10,10),(10,0)]
        result = PolygonROITool().compute(*pts, row_spacing=1.0, col_spacing=1.0)
        assert result.value == pytest.approx(100.0, rel=0.02)

    def test_triangle_area(self):
        # Right triangle with legs 6 and 8 → area = 24
        pts = [(0,0),(0,6),(8,0)]
        result = PolygonROITool().compute(*pts, row_spacing=1.0, col_spacing=1.0)
        assert result.value == pytest.approx(24.0, rel=0.02)

    def test_insufficient_points_raises(self):
        with pytest.raises(InsufficientPointsError):
            PolygonROITool().compute((0,0),(1,1))

    def test_vertex_count_in_extra(self):
        pts = [(0,0),(0,5),(5,5),(5,0)]
        result = PolygonROITool().compute(*pts)
        assert result.extra["vertices"] == 4


# ── HUSamplerTool ─────────────────────────────────────────────────────────────

class TestHUSamplerTool:
    def test_samples_correct_hu(self, phantom_slice):
        result = HUSamplerTool().compute((64,64), image=phantom_slice)
        assert result.value == pytest.approx(50.0, abs=1.0)

    def test_tissue_classification_in_extra(self, phantom_slice):
        result = HUSamplerTool().compute((20,20), image=phantom_slice)
        assert "tissue" in result.extra
        assert result.extra["tissue"] == "Bone (cancellous)"

    def test_no_image_returns_zero(self):
        result = HUSamplerTool().compute((0,0))
        assert result.value == pytest.approx(0.0)

    def test_unit(self, phantom_slice):
        result = HUSamplerTool().compute((0,0), image=phantom_slice)
        assert result.unit == "HU"


# ── MeasurementResult ─────────────────────────────────────────────────────────

class TestMeasurementResult:
    def test_summary_contains_tool_name(self):
        r = MeasurementResult(tool_name="Distance", value=12.5, unit="mm")
        assert "Distance" in r.summary()
        assert "12.50" in r.summary()

    def test_measurement_id_unique(self):
        ids = {MeasurementResult(tool_name="T", value=0, unit="").measurement_id
               for _ in range(100)}
        assert len(ids) == 100


# ── MeasurementManager ────────────────────────────────────────────────────────

class TestMeasurementManager:
    def test_add_and_retrieve(self, clean_manager):
        r = MeasurementResult(tool_name="Distance", value=5.0, unit="mm")
        clean_manager.add(r)
        assert clean_manager.get(r.measurement_id) is r

    def test_len(self, clean_manager):
        for i in range(5):
            clean_manager.add(MeasurementResult(tool_name="T", value=float(i), unit="mm"))
        assert len(clean_manager) == 5

    def test_remove(self, clean_manager):
        r = MeasurementResult(tool_name="T", value=1.0, unit="mm")
        clean_manager.add(r)
        clean_manager.remove(r.measurement_id)
        assert clean_manager.get(r.measurement_id) is None
        assert len(clean_manager) == 0

    def test_clear(self, clean_manager):
        for _ in range(3):
            clean_manager.add(MeasurementResult(tool_name="T", value=1.0, unit="mm"))
        clean_manager.clear()
        assert len(clean_manager) == 0

    def test_event_emitted_on_add(self, clean_manager):
        received = []
        event_bus.subscribe(MeasurementAddedEvent, received.append)
        clean_manager.add(MeasurementResult(tool_name="D", value=1.0, unit="mm"))
        assert len(received) == 1
        assert received[0].measurement_type == "D"

    def test_event_emitted_on_remove(self, clean_manager):
        removed = []
        event_bus.subscribe(MeasurementRemovedEvent, removed.append)
        r = MeasurementResult(tool_name="D", value=1.0, unit="mm")
        clean_manager.add(r)
        clean_manager.remove(r.measurement_id)
        assert len(removed) == 1
        assert removed[0].measurement_id == r.measurement_id

    def test_save_and_load_json(self, clean_manager, tmp_path):
        clean_manager.add(MeasurementResult(
            tool_name="Distance", value=42.5, unit="mm",
            extra={"dx_mm": 30.0, "dy_mm": 28.0}
        ))
        json_path = tmp_path / "measurements.json"
        clean_manager.save_json(json_path)

        manager2 = MeasurementManager()
        count = manager2.load_json(json_path)
        assert count == 1
        items = manager2.all()
        assert items[0].value == pytest.approx(42.5)
        assert items[0].tool_name == "Distance"

    def test_remove_nonexistent_no_crash(self, clean_manager):
        clean_manager.remove("does-not-exist")  # should not raise

    def test_all_returns_copy(self, clean_manager):
        clean_manager.add(MeasurementResult(tool_name="T", value=1.0, unit="mm"))
        items = clean_manager.all()
        items.clear()
        assert len(clean_manager) == 1
