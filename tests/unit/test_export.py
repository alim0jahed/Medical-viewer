"""
tests/unit/test_export.py
==========================
Unit tests for Phase 13 — ExportService and all concrete exporters.

Uses tmp_path for all I/O; no Qt display required.
VTK-dependent tests (STLExporter) are skipped when VTK is not installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.exceptions import ExportError, UnsupportedFormatError
from services.export_service import (
    DicomExporter,
    ExportService,
    ImageExporter,
    StackExporter,
    STLExporter,
)

# ── Optional VTK ─────────────────────────────────────────────────────────────
try:
    import vtk  # noqa: F401
    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False


# ════════════════════════════════════════════════════════════════════════════
# Fixtures
# ════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def ct_slice() -> np.ndarray:
    """128×128 float32 HU slice with a soft-tissue region."""
    img = np.full((128, 128), -1000.0, dtype=np.float32)
    img[32:96, 32:96] = 50.0
    return img


@pytest.fixture
def ct_volume() -> np.ndarray:
    """10×64×64 float32 HU volume."""
    vol = np.full((10, 64, 64), -1000.0, dtype=np.float32)
    vol[3:7, 16:48, 16:48] = 100.0
    return vol


# ════════════════════════════════════════════════════════════════════════════
# ImageExporter
# ════════════════════════════════════════════════════════════════════════════

class TestImageExporter:

    def test_export_png(self, ct_slice, tmp_path):
        path = tmp_path / "slice.png"
        ImageExporter().export(ct_slice, path, window=400, level=40)
        assert path.exists()
        assert path.stat().st_size > 0

    def test_export_jpeg(self, ct_slice, tmp_path):
        path = tmp_path / "slice.jpg"
        ImageExporter().export(ct_slice, path, window=400, level=40, quality=80)
        assert path.exists()

    def test_export_tiff(self, ct_slice, tmp_path):
        path = tmp_path / "slice.tiff"
        ImageExporter().export(ct_slice, path, window=400, level=40)
        assert path.exists()

    def test_export_bmp(self, ct_slice, tmp_path):
        path = tmp_path / "slice.bmp"
        ImageExporter().export(ct_slice, path, window=400, level=40)
        assert path.exists()

    def test_unsupported_extension_raises(self, ct_slice, tmp_path):
        path = tmp_path / "slice.xyz"
        with pytest.raises(UnsupportedFormatError):
            ImageExporter().export(ct_slice, path)

    def test_3d_input_raises(self, ct_volume, tmp_path):
        path = tmp_path / "vol.png"
        with pytest.raises(ExportError):
            ImageExporter().export(ct_volume, path)

    def test_creates_parent_directories(self, ct_slice, tmp_path):
        path = tmp_path / "sub" / "deep" / "slice.png"
        ImageExporter().export(ct_slice, path, window=400, level=40)
        assert path.exists()

    def test_output_is_grayscale(self, ct_slice, tmp_path):
        from PIL import Image as PILImage
        path = tmp_path / "slice.png"
        ImageExporter().export(ct_slice, path, window=400, level=40)
        img = PILImage.open(path)
        assert img.mode in ("L", "P"), f"Expected greyscale, got {img.mode}"

    def test_output_correct_size(self, ct_slice, tmp_path):
        from PIL import Image as PILImage
        path = tmp_path / "slice.png"
        ImageExporter().export(ct_slice, path, window=400, level=40)
        img = PILImage.open(path)
        assert img.size == (128, 128)

    def test_different_wl_produces_different_output(self, ct_slice, tmp_path):
        from PIL import Image as PILImage
        p1 = tmp_path / "narrow.png"
        p2 = tmp_path / "wide.png"
        ImageExporter().export(ct_slice, p1, window=50, level=50)
        ImageExporter().export(ct_slice, p2, window=2000, level=0)
        arr1 = np.array(PILImage.open(p1))
        arr2 = np.array(PILImage.open(p2))
        assert not np.array_equal(arr1, arr2)

    def test_supported_extensions_list(self):
        exts = ImageExporter().supported_extensions
        assert ".png"  in exts
        assert ".jpg"  in exts
        assert ".tiff" in exts
        assert ".bmp"  in exts

    def test_name_property(self):
        assert ImageExporter().name == "Image"


# ════════════════════════════════════════════════════════════════════════════
# StackExporter
# ════════════════════════════════════════════════════════════════════════════

class TestStackExporter:

    def test_exports_correct_number_of_files(self, ct_volume, tmp_path):
        StackExporter().export(ct_volume, tmp_path, window=400, level=40)
        files = list(tmp_path.glob("*.png"))
        assert len(files) == ct_volume.shape[0]

    def test_custom_prefix(self, ct_volume, tmp_path):
        StackExporter().export(ct_volume, tmp_path, window=400, level=40, prefix="ct")
        files = list(tmp_path.glob("ct_*.png"))
        assert len(files) == ct_volume.shape[0]

    def test_jpeg_extension(self, ct_volume, tmp_path):
        StackExporter().export(ct_volume, tmp_path, window=400, level=40, extension=".jpg")
        files = list(tmp_path.glob("*.jpg"))
        assert len(files) == ct_volume.shape[0]

    def test_progress_callback_called_correct_times(self, ct_volume, tmp_path):
        progress: list[tuple[int, int]] = []
        StackExporter().export(
            ct_volume, tmp_path, window=400, level=40,
            on_progress=lambda c, t: progress.append((c, t)),
        )
        assert len(progress) == ct_volume.shape[0]

    def test_progress_final_value_equals_total(self, ct_volume, tmp_path):
        totals: list[int] = []
        currents: list[int] = []
        StackExporter().export(
            ct_volume, tmp_path, window=400, level=40,
            on_progress=lambda c, t: (currents.append(c), totals.append(t)),
        )
        assert currents[-1] == ct_volume.shape[0]
        assert totals[-1]   == ct_volume.shape[0]

    def test_unsupported_extension_raises(self, ct_volume, tmp_path):
        with pytest.raises(UnsupportedFormatError):
            StackExporter().export(ct_volume, tmp_path, extension=".xyz")

    def test_2d_input_raises(self, ct_slice, tmp_path):
        with pytest.raises(ExportError):
            StackExporter().export(ct_slice, tmp_path)

    def test_creates_output_directory(self, ct_volume, tmp_path):
        out = tmp_path / "new_dir"
        assert not out.exists()
        StackExporter().export(ct_volume, out, window=400, level=40)
        assert out.is_dir()

    def test_filenames_are_zero_padded(self, ct_volume, tmp_path):
        StackExporter().export(ct_volume, tmp_path, window=400, level=40)
        names = sorted(f.name for f in tmp_path.glob("*.png"))
        assert names[0] == "slice_0000.png"
        assert names[-1] == f"slice_{ct_volume.shape[0] - 1:04d}.png"

    def test_extension_without_dot(self, ct_volume, tmp_path):
        """Extension can be passed with or without leading dot."""
        StackExporter().export(ct_volume, tmp_path, window=400, level=40, extension="png")
        files = list(tmp_path.glob("*.png"))
        assert len(files) == ct_volume.shape[0]

    def test_name_property(self):
        assert StackExporter().name == "Image Stack"


# ════════════════════════════════════════════════════════════════════════════
# STLExporter (requires VTK)
# ════════════════════════════════════════════════════════════════════════════

@pytest.mark.skipif(not VTK_AVAILABLE, reason="VTK not installed")
class TestSTLExporter:

    @pytest.fixture
    def extractor(self):
        from rendering.surface_extractor import SurfaceExtractor
        vol = np.full((20, 20, 20), -1000.0, dtype=np.float32)
        vol[5:15, 5:15, 5:15] = 500.0
        se = SurfaceExtractor()
        se.extract(vol, iso_value=0.0, smooth_iterations=0)
        return se

    def test_export_stl_binary(self, extractor, tmp_path):
        path = tmp_path / "mesh.stl"
        STLExporter().export(extractor, path, binary=True)
        assert path.exists()
        # Binary STL header is 80 bytes + 4-byte triangle count
        assert path.stat().st_size >= 84

    def test_export_stl_ascii(self, extractor, tmp_path):
        path = tmp_path / "mesh.stl"
        STLExporter().export(extractor, path, binary=False)
        content = path.read_text(errors="replace")
        assert "solid" in content.lower()

    def test_export_obj(self, extractor, tmp_path):
        path = tmp_path / "mesh.obj"
        STLExporter().export(extractor, path)
        assert path.exists()
        content = path.read_text(errors="replace")
        assert "v " in content      # at least some vertices

    def test_unsupported_extension_raises(self, extractor, tmp_path):
        with pytest.raises(UnsupportedFormatError):
            STLExporter().export(extractor, tmp_path / "mesh.fbx")

    def test_non_extractor_raises(self, tmp_path):
        with pytest.raises(ExportError):
            STLExporter().export("not_an_extractor", tmp_path / "mesh.stl")

    def test_name_property(self):
        assert "STL" in STLExporter().name or "Surface" in STLExporter().name


# ════════════════════════════════════════════════════════════════════════════
# DicomExporter
# ════════════════════════════════════════════════════════════════════════════

class TestDicomExporter:

    def test_export_creates_dcm_file(self, ct_slice, tmp_path):
        path = tmp_path / "sc.dcm"
        DicomExporter().export(ct_slice, path, window=400, level=40)
        assert path.exists()
        assert path.stat().st_size > 128   # at least DICOM preamble

    def test_output_is_valid_dicom(self, ct_slice, tmp_path):
        import pydicom
        path = tmp_path / "sc.dcm"
        DicomExporter().export(
            ct_slice, path, window=400, level=40, patient_name="Test^Patient"
        )
        ds = pydicom.dcmread(str(path))
        assert "Test" in str(ds.PatientName)

    def test_rows_and_columns_correct(self, ct_slice, tmp_path):
        import pydicom
        path = tmp_path / "sc.dcm"
        DicomExporter().export(ct_slice, path, window=400, level=40)
        ds = pydicom.dcmread(str(path))
        assert ds.Rows    == ct_slice.shape[0]
        assert ds.Columns == ct_slice.shape[1]

    def test_pixel_array_shape(self, ct_slice, tmp_path):
        import pydicom
        path = tmp_path / "sc.dcm"
        DicomExporter().export(ct_slice, path, window=400, level=40)
        ds = pydicom.dcmread(str(path))
        pixels = ds.pixel_array
        assert pixels.shape == (ct_slice.shape[0], ct_slice.shape[1])

    def test_3d_input_raises(self, ct_volume, tmp_path):
        with pytest.raises(ExportError):
            DicomExporter().export(ct_volume, tmp_path / "sc.dcm")

    def test_patient_name_embedded(self, ct_slice, tmp_path):
        import pydicom
        path = tmp_path / "sc.dcm"
        DicomExporter().export(ct_slice, path, patient_name="Doe^John")
        ds = pydicom.dcmread(str(path))
        assert "Doe" in str(ds.PatientName)

    def test_study_uid_embedded(self, ct_slice, tmp_path):
        import pydicom
        path = tmp_path / "sc.dcm"
        test_uid = "1.2.3.4.5.6.7.8.9"
        DicomExporter().export(ct_slice, path, study_uid=test_uid)
        ds = pydicom.dcmread(str(path))
        assert str(ds.StudyInstanceUID) == test_uid

    def test_auto_generates_uid_when_empty(self, ct_slice, tmp_path):
        import pydicom
        path = tmp_path / "sc.dcm"
        DicomExporter().export(ct_slice, path, study_uid="")
        ds = pydicom.dcmread(str(path))
        assert ds.StudyInstanceUID is not None
        assert len(str(ds.StudyInstanceUID)) > 0

    def test_creates_parent_directories(self, ct_slice, tmp_path):
        path = tmp_path / "deep" / "nested" / "sc.dcm"
        DicomExporter().export(ct_slice, path, window=400, level=40)
        assert path.exists()

    def test_name_property(self):
        assert "DICOM" in DicomExporter().name or "Secondary" in DicomExporter().name


# ════════════════════════════════════════════════════════════════════════════
# ExportService façade
# ════════════════════════════════════════════════════════════════════════════

class TestExportService:

    def test_export_slice_png(self, ct_slice, tmp_path):
        path = tmp_path / "out.png"
        ExportService().export_slice(ct_slice, path, window=400, level=40)
        assert path.exists()

    def test_export_slice_jpeg(self, ct_slice, tmp_path):
        path = tmp_path / "out.jpg"
        ExportService().export_slice(ct_slice, path, window=400, level=40, quality=85)
        assert path.exists()

    def test_export_stack_creates_files(self, ct_volume, tmp_path):
        out = tmp_path / "stack"
        ExportService().export_stack(ct_volume, out, window=400, level=40)
        assert len(list(out.glob("*.png"))) == ct_volume.shape[0]

    def test_export_dicom_creates_dcm(self, ct_slice, tmp_path):
        path = tmp_path / "out.dcm"
        ExportService().export_dicom(ct_slice, path, window=400, level=40)
        assert path.exists()

    def test_supported_extensions_non_empty(self):
        exts = ExportService().supported_extensions()
        assert len(exts) > 0

    def test_supported_extensions_includes_png(self):
        assert ".png" in ExportService().supported_extensions()

    def test_supported_extensions_includes_dcm(self):
        assert ".dcm" in ExportService().supported_extensions()

    def test_supported_extensions_includes_stl(self):
        assert ".stl" in ExportService().supported_extensions()

    def test_export_stl_non_extractor_raises(self, tmp_path):
        with pytest.raises(ExportError):
            ExportService().export_stl("bad_data", tmp_path / "x.stl")

    def test_export_stack_async_runs_in_thread(self, ct_volume, tmp_path):
        """export_stack_async returns a Thread and calls on_done."""
        import threading
        done_event = threading.Event()
        errors: list[Exception] = []

        def on_done(exc):
            if exc:
                errors.append(exc)
            done_event.set()

        t = ExportService().export_stack_async(
            ct_volume, tmp_path / "async_stack",
            window=400, level=40,
            on_done=on_done,
        )
        assert isinstance(t, threading.Thread)
        done_event.wait(timeout=30)
        assert not errors, f"Async export failed: {errors[0]}"
        files = list((tmp_path / "async_stack").glob("*.png"))
        assert len(files) == ct_volume.shape[0]

    def test_export_stack_async_progress_callback(self, ct_volume, tmp_path):
        """on_progress is called once per slice."""
        import threading
        done_event = threading.Event()
        progress_calls: list[tuple[int, int]] = []

        ExportService().export_stack_async(
            ct_volume, tmp_path / "p_stack",
            window=400, level=40,
            on_progress=lambda c, t: progress_calls.append((c, t)),
            on_done=lambda _: done_event.set(),
        )
        done_event.wait(timeout=30)
        assert len(progress_calls) == ct_volume.shape[0]

    def test_export_stack_async_error_forwarded(self, tmp_path):
        """If export fails, on_done receives the exception."""
        import threading
        done_event = threading.Event()
        captured: list[Optional[Exception]] = []

        # Pass a 2-D array to StackExporter — it will raise ExportError
        bad_data = np.zeros((64, 64), dtype=np.float32)

        ExportService().export_stack_async(
            bad_data, tmp_path / "err_stack",   # type: ignore[arg-type]
            on_done=lambda e: (captured.append(e), done_event.set()),
        )
        done_event.wait(timeout=10)
        assert len(captured) == 1
        assert captured[0] is not None      # exception forwarded


# ════════════════════════════════════════════════════════════════════════════
# Window-level integration
# ════════════════════════════════════════════════════════════════════════════

class TestWindowLevelIntegration:
    """Verify that the W/L applied by exporters matches apply_window_level."""

    def test_slice_pixels_respect_window(self, tmp_path):
        from PIL import Image as PILImage
        from dicom.volume_builder import apply_window_level

        # All-zero slice (= 0 HU, which is the window centre for W=400, L=0)
        s = np.zeros((64, 64), dtype=np.float32)
        path = tmp_path / "wl.png"
        ImageExporter().export(s, path, window=400, level=0)
        arr = np.array(PILImage.open(path))
        # 0 HU at the centre of W=400 L=0 → should be mid-grey ≈ 128
        mean = arr.mean()
        assert 120 <= mean <= 136, f"Expected ≈128, got {mean:.1f}"

    def test_bone_window_makes_air_black(self, tmp_path):
        from PIL import Image as PILImage

        # Air slice (-1000 HU), Bone window W=1500, L=400
        # lower = 400 - 750 = -350  →  -1000 < -350  →  all pixels should be 0
        s = np.full((64, 64), -1000.0, dtype=np.float32)
        path = tmp_path / "bone.png"
        ImageExporter().export(s, path, window=1500, level=400)
        arr = np.array(PILImage.open(path))
        assert arr.max() == 0, "Air at Bone window should be pure black"
