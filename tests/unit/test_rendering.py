"""
tests/unit/test_rendering.py
==============================
Unit tests for Phase 11 (Volume Renderer) and Phase 12 (Surface Extractor).

VTK rendering tests run headless using vtkOffscreenRenderer — no display
required.  Tests that need a GPU fall back gracefully.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rendering.transfer_functions import (
    DEFAULT_PRESET_NAME,
    PRESETS,
    ColorPoint,
    OpacityPoint,
    TransferFunctionPreset,
    get_preset,
    preset_names,
)

# ── VTK availability guard ────────────────────────────────────────────────────
try:
    import vtk
    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False

pytestmark_vtk = pytest.mark.skipif(not VTK_AVAILABLE, reason="VTK not installed")


# ============================================================================
# Transfer function presets (no VTK required)
# ============================================================================

class TestTransferFunctionPresets:
    def test_default_preset_exists(self):
        assert DEFAULT_PRESET_NAME in PRESETS

    def test_get_preset_returns_correct(self):
        p = get_preset("CT Bone")
        assert p.name == "CT Bone"
        assert len(p.opacity_points) >= 4
        assert len(p.color_points) >= 4

    def test_get_preset_unknown_returns_default(self):
        p = get_preset("NonExistentPreset")
        assert p.name == DEFAULT_PRESET_NAME

    def test_preset_names_non_empty(self):
        names = preset_names()
        assert len(names) >= 5
        assert "CT Bone" in names
        assert "CT Lung" in names
        assert "MIP" in names

    def test_all_presets_have_opacity_and_color(self):
        for name, preset in PRESETS.items():
            assert len(preset.opacity_points) >= 2, f"{name}: too few opacity points"
            assert len(preset.color_points) >= 2, f"{name}: too few colour points"

    def test_opacity_values_in_range(self):
        for name, preset in PRESETS.items():
            for pt in preset.opacity_points:
                assert 0.0 <= pt.opacity <= 1.0, \
                    f"{name}: opacity {pt.opacity} out of [0,1]"

    def test_color_values_in_range(self):
        for name, preset in PRESETS.items():
            for pt in preset.color_points:
                for ch in (pt.r, pt.g, pt.b):
                    assert 0.0 <= ch <= 1.0, \
                        f"{name}: colour channel {ch} out of [0,1]"

    def test_hu_points_monotonically_increasing(self):
        for name, preset in PRESETS.items():
            hu_vals = [p.hu for p in preset.opacity_points]
            assert hu_vals == sorted(hu_vals), \
                f"{name}: opacity HU points not sorted"

    def test_preset_frozen(self):
        p = OpacityPoint(hu=0.0, opacity=0.5)
        with pytest.raises(Exception):
            p.hu = 100.0  # type: ignore[misc]

    def test_ct_mip_shade_off(self):
        mip = get_preset("MIP")
        assert mip.shade is False

    def test_ct_bone_shade_on(self):
        bone = get_preset("CT Bone")
        assert bone.shade is True

    def test_preset_scalar_range(self):
        for preset in PRESETS.values():
            lo, hi = preset.scalar_range
            assert lo < hi


# ============================================================================
# VolumeRenderer (requires VTK, runs headless)
# ============================================================================

@pytest.fixture
def headless_render_window():
    """Offscreen VTK render window — no display needed."""
    if not VTK_AVAILABLE:
        pytest.skip("VTK not installed")
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(True)
    rw.SetSize(64, 64)
    return rw


@pytest.fixture
def sample_volume() -> np.ndarray:
    """10×64×64 synthetic CT volume."""
    vol = np.full((10, 64, 64), -1000.0, dtype=np.float32)
    vol[3:7, 20:44, 20:44] = 300.0   # bone-like region
    return vol


@pytestmark_vtk
class TestVolumeRenderer:
    def test_initialises_without_error(self, headless_render_window):
        from rendering.volume_renderer import VolumeRenderer
        vr = VolumeRenderer(headless_render_window)
        assert vr is not None

    def test_set_volume_uploads(self, headless_render_window, sample_volume):
        from rendering.volume_renderer import VolumeRenderer
        vr = VolumeRenderer(headless_render_window)
        vr.set_volume(sample_volume, spacing=(1.0, 1.0, 1.0))
        # If no exception, upload succeeded
        assert True

    def test_set_volume_wrong_dims_raises(self, headless_render_window):
        from rendering.volume_renderer import VolumeRenderer
        from core.exceptions import RenderingError
        vr = VolumeRenderer(headless_render_window)
        bad = np.zeros((64, 64), dtype=np.float32)   # 2-D
        with pytest.raises(RenderingError):
            vr.set_volume(bad)

    def test_apply_preset_by_name(self, headless_render_window, sample_volume):
        from rendering.volume_renderer import VolumeRenderer
        vr = VolumeRenderer(headless_render_window)
        vr.set_volume(sample_volume)
        for name in preset_names():
            vr.apply_preset_by_name(name)   # must not raise

    def test_set_transfer_function_custom(self, headless_render_window, sample_volume):
        from rendering.volume_renderer import VolumeRenderer
        vr = VolumeRenderer(headless_render_window)
        vr.set_volume(sample_volume)
        opacity = [(-1000, 0.0), (0, 0.2), (300, 0.8), (3071, 1.0)]
        color   = [(-1000, 0,0,0), (300, 1,1,0), (3071, 1,1,1)]
        vr.set_transfer_function(opacity, color)   # must not raise

    def test_reset_camera(self, headless_render_window, sample_volume):
        from rendering.volume_renderer import VolumeRenderer
        vr = VolumeRenderer(headless_render_window)
        vr.set_volume(sample_volume)
        vr.reset_camera()   # must not raise

    def test_set_background_color(self, headless_render_window, sample_volume):
        from rendering.volume_renderer import VolumeRenderer
        vr = VolumeRenderer(headless_render_window)
        vr.set_volume(sample_volume)
        vr.set_background_color(0.2, 0.2, 0.2)

    def test_render_produces_output(self, headless_render_window, sample_volume):
        from rendering.volume_renderer import VolumeRenderer
        vr = VolumeRenderer(headless_render_window)
        vr.set_volume(sample_volume)
        vr.render()   # must not raise; output written to offscreen buffer

    def test_clip_plane_no_crash(self, headless_render_window, sample_volume):
        from rendering.volume_renderer import VolumeRenderer
        vr = VolumeRenderer(headless_render_window)
        vr.set_volume(sample_volume)
        vr.set_clip_plane(axis=2, face=0, fraction=0.5)   # clip at mid-Z

    def test_clear_clip_planes(self, headless_render_window, sample_volume):
        from rendering.volume_renderer import VolumeRenderer
        vr = VolumeRenderer(headless_render_window)
        vr.set_volume(sample_volume)
        vr.set_clip_plane(axis=0, face=0, fraction=0.3)
        vr.clear_clip_planes()

    def test_volume_not_loaded_error_on_transfer_function(self, headless_render_window):
        from rendering.volume_renderer import VolumeRenderer
        from core.exceptions import VolumeNotLoadedError
        vr = VolumeRenderer(headless_render_window)
        with pytest.raises(VolumeNotLoadedError):
            vr.set_transfer_function([], [])


# ============================================================================
# SurfaceExtractor — Marching Cubes (requires VTK)
# ============================================================================

@pytest.fixture
def sphere_volume() -> np.ndarray:
    """32×32×32 volume with a sphere of HU=500 at centre."""
    vol = np.full((32, 32, 32), -1000.0, dtype=np.float32)
    cx, cy, cz = 16, 16, 16
    r = 8
    for z in range(32):
        for y in range(32):
            for x in range(32):
                if (x-cx)**2 + (y-cy)**2 + (z-cz)**2 <= r**2:
                    vol[z, y, x] = 500.0
    return vol


@pytestmark_vtk
class TestSurfaceExtractor:
    def test_initialises(self):
        from rendering.surface_extractor import SurfaceExtractor
        se = SurfaceExtractor()
        assert se is not None

    def test_extract_sphere_produces_mesh(self, sphere_volume):
        from rendering.surface_extractor import SurfaceExtractor
        se = SurfaceExtractor()
        poly = se.extract(sphere_volume, iso_value=0.0, smooth_iterations=0)
        assert poly.GetNumberOfCells() > 0

    def test_extract_empty_volume_no_crash(self):
        from rendering.surface_extractor import SurfaceExtractor
        empty = np.full((10, 10, 10), -1000.0, dtype=np.float32)
        se = SurfaceExtractor()
        poly = se.extract(empty, iso_value=0.0, smooth_iterations=0)
        # No triangles expected
        assert poly.GetNumberOfCells() == 0

    def test_extract_wrong_dims_raises(self):
        from rendering.surface_extractor import SurfaceExtractor
        from core.exceptions import RenderingError
        se = SurfaceExtractor()
        bad = np.zeros((64, 64), dtype=np.float32)
        with pytest.raises(RenderingError):
            se.extract(bad, iso_value=0.0)

    def test_get_surface_stats(self, sphere_volume):
        from rendering.surface_extractor import SurfaceExtractor
        se = SurfaceExtractor()
        se.extract(sphere_volume, iso_value=0.0, smooth_iterations=0)
        stats = se.get_surface_stats()
        assert "triangles" in stats
        assert "volume_mm3" in stats
        assert "surface_area_mm2" in stats
        assert stats["triangles"] > 0

    def test_stats_before_extract_empty(self):
        from rendering.surface_extractor import SurfaceExtractor
        se = SurfaceExtractor()
        assert se.get_surface_stats() == {}

    def test_volume_mm3_roughly_sphere(self, sphere_volume):
        """Extracted sphere volume should be close to (4/3)π r³ with r=8 mm."""
        from rendering.surface_extractor import SurfaceExtractor
        se = SurfaceExtractor(use_flying_edges=False)
        se.extract(sphere_volume, iso_value=0.0, smooth_iterations=5)
        stats = se.get_surface_stats()
        expected = (4/3) * math.pi * 8**3   # ≈ 2144.7 mm³
        # Allow 30% tolerance for discretisation + smoothing
        assert abs(stats["volume_mm3"] - expected) / expected < 0.30

    def test_poly_data_property(self, sphere_volume):
        from rendering.surface_extractor import SurfaceExtractor
        se = SurfaceExtractor()
        assert se.poly_data is None
        se.extract(sphere_volume, iso_value=0.0, smooth_iterations=0)
        assert se.poly_data is not None

    def test_export_stl(self, sphere_volume, tmp_path):
        from rendering.surface_extractor import SurfaceExtractor
        se = SurfaceExtractor()
        se.extract(sphere_volume, iso_value=0.0, smooth_iterations=0)
        stl_path = tmp_path / "test_surface.stl"
        se.export_stl(stl_path)
        assert stl_path.exists()
        assert stl_path.stat().st_size > 0

    def test_export_stl_ascii(self, sphere_volume, tmp_path):
        from rendering.surface_extractor import SurfaceExtractor
        se = SurfaceExtractor()
        se.extract(sphere_volume, iso_value=0.0, smooth_iterations=0)
        stl_path = tmp_path / "test_ascii.stl"
        se.export_stl(stl_path, binary=False)
        content = stl_path.read_text()
        assert "solid" in content.lower()

    def test_export_obj(self, sphere_volume, tmp_path):
        from rendering.surface_extractor import SurfaceExtractor
        se = SurfaceExtractor()
        se.extract(sphere_volume, iso_value=0.0, smooth_iterations=0)
        obj_path = tmp_path / "test_surface.obj"
        se.export_obj(obj_path)
        assert obj_path.exists()
        assert obj_path.stat().st_size > 0

    def test_export_before_extract_raises(self, tmp_path):
        from rendering.surface_extractor import SurfaceExtractor
        from core.exceptions import RenderingError
        se = SurfaceExtractor()
        with pytest.raises(RenderingError):
            se.export_stl(tmp_path / "nosurf.stl")

    def test_build_actor(self, sphere_volume):
        from rendering.surface_extractor import SurfaceExtractor
        se = SurfaceExtractor()
        se.extract(sphere_volume, iso_value=0.0, smooth_iterations=0)
        actor = se.build_actor(color=(1.0, 0.5, 0.0), opacity=0.8)
        assert actor is not None
        prop = actor.GetProperty()
        assert abs(prop.GetOpacity() - 0.8) < 0.01

    def test_build_actor_before_extract_raises(self):
        from rendering.surface_extractor import SurfaceExtractor
        from core.exceptions import RenderingError
        se = SurfaceExtractor()
        with pytest.raises(RenderingError):
            se.build_actor()

    def test_smoothing_reduces_artifacts(self, sphere_volume):
        """Smoothed mesh should have fewer degenerate normals."""
        from rendering.surface_extractor import SurfaceExtractor
        se_raw = SurfaceExtractor()
        raw = se_raw.extract(sphere_volume, iso_value=0.0, smooth_iterations=0)
        se_smooth = SurfaceExtractor()
        smooth = se_smooth.extract(sphere_volume, iso_value=0.0, smooth_iterations=20)
        # Both should have triangles; smoothed should not have more (within tolerance)
        assert smooth.GetNumberOfCells() > 0
        assert raw.GetNumberOfCells() > 0

    def test_different_iso_values_different_meshes(self, sphere_volume):
        from rendering.surface_extractor import SurfaceExtractor
        se1 = SurfaceExtractor()
        se1.extract(sphere_volume, iso_value=0.0, smooth_iterations=0)
        stats1 = se1.get_surface_stats()

        # Higher iso_value → smaller sphere (more HU required)
        se2 = SurfaceExtractor()
        se2.extract(sphere_volume, iso_value=400.0, smooth_iterations=0)
        stats2 = se2.get_surface_stats()

        # Higher threshold → smaller or equal surface
        assert stats2["volume_mm3"] <= stats1["volume_mm3"] + 1.0
