"""
services/export_service.py
===========================
Export service — all output formats.

Exporters
---------
* ImageExporter      — single HU slice  →  PNG / JPEG / TIFF / BMP
* StackExporter      — 3-D volume       →  numbered image series
* ScreenshotExporter — Qt widget        →  PNG (via QWidget.grab)
* STLExporter        — surface mesh     →  STL (binary/ASCII) or OBJ
* DicomExporter      — processed slice  →  DICOM Secondary Capture

All concrete exporters implement IExporter from core/interfaces.py.
ExportService is the high-level façade callers use.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from core.exceptions import ExportError, UnsupportedFormatError
from core.interfaces import IExporter
from core.logger import get_logger
from dicom.volume_builder import apply_window_level

log = get_logger(__name__)

# ── Supported image extensions ────────────────────────────────────────────────
_IMAGE_EXTENSIONS: set[str] = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}


# ════════════════════════════════════════════════════════════════════════════
# ImageExporter
# ════════════════════════════════════════════════════════════════════════════

class ImageExporter(IExporter):
    """Export a single 2-D HU slice to a raster image file via Pillow."""

    @property
    def name(self) -> str:
        return "Image"

    @property
    def supported_extensions(self) -> list[str]:
        return list(_IMAGE_EXTENSIONS)

    def export(
        self,
        data: np.ndarray,
        output_path: Path,
        window: float = 400.0,
        level: float = 40.0,
        quality: int = 95,
        **_: Any,
    ) -> None:
        """
        Parameters
        ----------
        data        : 2-D float32 HU array.
        output_path : Destination file (.png / .jpg / .tiff / .bmp).
        window      : Window width in HU.
        level       : Window centre in HU.
        quality     : JPEG quality 1-100 (ignored for lossless formats).
        """
        from PIL import Image as PILImage

        ext = output_path.suffix.lower()
        if ext not in _IMAGE_EXTENSIONS:
            raise UnsupportedFormatError(
                f"ImageExporter does not support '{ext}'. "
                f"Use one of: {sorted(_IMAGE_EXTENSIONS)}"
            )
        if data.ndim != 2:
            raise ExportError(
                f"ImageExporter expects a 2-D array; got shape {data.shape}"
            )

        u8 = apply_window_level(data, window, level)
        img = PILImage.fromarray(u8, mode="L")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {}
        if ext in (".jpg", ".jpeg"):
            kwargs["quality"] = quality
            kwargs["optimize"] = True

        img.save(str(output_path), **kwargs)
        log.info("ImageExporter: wrote {}", output_path)


# ════════════════════════════════════════════════════════════════════════════
# StackExporter
# ════════════════════════════════════════════════════════════════════════════

class StackExporter(IExporter):
    """Export an entire 3-D volume as a numbered series of image files."""

    @property
    def name(self) -> str:
        return "Image Stack"

    @property
    def supported_extensions(self) -> list[str]:
        return list(_IMAGE_EXTENSIONS)

    def export(
        self,
        data: np.ndarray,
        output_path: Path,
        window: float = 400.0,
        level: float = 40.0,
        extension: str = ".png",
        prefix: str = "slice",
        on_progress: Optional[Callable[[int, int], None]] = None,
        **_: Any,
    ) -> None:
        """
        Parameters
        ----------
        data        : 3-D float32 HU volume (slices, rows, cols).
        output_path : Directory to write numbered files into.
        window/level: Window/level for rendering.
        extension   : Output file extension ('.png', '.jpg', …).
        prefix      : Filename prefix  →  '<prefix>_0001.png'.
        on_progress : Optional callback(current, total) for progress reporting.
        """
        if data.ndim != 3:
            raise ExportError(
                f"StackExporter expects a 3-D volume; got shape {data.shape}"
            )
        ext = extension if extension.startswith(".") else f".{extension}"
        if ext not in _IMAGE_EXTENSIONS:
            raise UnsupportedFormatError(
                f"StackExporter does not support '{ext}'."
            )

        output_path.mkdir(parents=True, exist_ok=True)
        n_slices = data.shape[0]
        img_exp = ImageExporter()

        for idx in range(n_slices):
            fname = output_path / f"{prefix}_{idx:04d}{ext}"
            img_exp.export(data[idx], fname, window=window, level=level)
            if on_progress is not None:
                on_progress(idx + 1, n_slices)

        log.info("StackExporter: {} slices → {}", n_slices, output_path)


# ════════════════════════════════════════════════════════════════════════════
# ScreenshotExporter
# ════════════════════════════════════════════════════════════════════════════

class ScreenshotExporter(IExporter):
    """Capture a QWidget as a PNG screenshot using Qt's grab() API."""

    @property
    def name(self) -> str:
        return "Screenshot"

    @property
    def supported_extensions(self) -> list[str]:
        return [".png"]

    def export(
        self,
        data: Any,        # QWidget
        output_path: Path,
        **_: Any,
    ) -> None:
        """
        Parameters
        ----------
        data        : A QWidget (must have a `grab()` method).
        output_path : Destination .png file.
        """
        if not hasattr(data, "grab"):
            raise ExportError(
                "ScreenshotExporter: data must be a QWidget with a grab() method."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pixmap = data.grab()
        if not pixmap.save(str(output_path), "PNG"):
            raise ExportError(
                f"ScreenshotExporter: Qt failed to save pixmap to {output_path}"
            )
        log.info("ScreenshotExporter: screenshot → {}", output_path)


# ════════════════════════════════════════════════════════════════════════════
# STLExporter
# ════════════════════════════════════════════════════════════════════════════

class STLExporter(IExporter):
    """Export a Marching Cubes surface (SurfaceExtractor) to STL or OBJ."""

    @property
    def name(self) -> str:
        return "Surface (STL / OBJ)"

    @property
    def supported_extensions(self) -> list[str]:
        return [".stl", ".obj"]

    def export(
        self,
        data: Any,        # SurfaceExtractor instance
        output_path: Path,
        binary: bool = True,
        **_: Any,
    ) -> None:
        """
        Parameters
        ----------
        data        : A SurfaceExtractor instance with an extracted surface.
        output_path : Destination .stl or .obj file.
        binary      : True = binary STL (compact); False = ASCII STL.
        """
        from rendering.surface_extractor import SurfaceExtractor

        if not isinstance(data, SurfaceExtractor):
            raise ExportError(
                "STLExporter: 'data' must be a SurfaceExtractor instance. "
                "Extract a surface in the 3D viewer first."
            )

        ext = output_path.suffix.lower()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if ext == ".stl":
            data.export_stl(output_path, binary=binary)
        elif ext == ".obj":
            data.export_obj(output_path)
        else:
            raise UnsupportedFormatError(
                f"STLExporter does not support '{ext}'. Use .stl or .obj."
            )
        log.info("STLExporter: {} surface → {}", ext, output_path)


# ════════════════════════════════════════════════════════════════════════════
# DicomExporter
# ════════════════════════════════════════════════════════════════════════════

class DicomExporter(IExporter):
    """
    Export a processed slice as a DICOM Secondary Capture image.

    This implementation creates a valid, self-contained DICOM file.
    It does NOT copy original study tags — it creates a new Secondary
    Capture with embedded patient name and study UID.
    """

    @property
    def name(self) -> str:
        return "DICOM Secondary Capture"

    @property
    def supported_extensions(self) -> list[str]:
        return [".dcm"]

    def export(
        self,
        data: np.ndarray,
        output_path: Path,
        window: float = 400.0,
        level: float = 40.0,
        patient_name: str = "Anonymous",
        study_uid: str = "",
        **_: Any,
    ) -> None:
        """
        Parameters
        ----------
        data         : 2-D float32 HU array (the slice to export).
        output_path  : Destination .dcm file.
        window/level : Applied before export.
        patient_name : PatientName tag.
        study_uid    : StudyInstanceUID to embed (auto-generated if empty).
        """
        try:
            import pydicom
            from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
            from pydicom.uid import (
                ExplicitVRLittleEndian,
                SecondaryCaptureImageStorage,
                generate_uid,
            )
        except ImportError as exc:
            raise ExportError(
                "DicomExporter requires pydicom. "
                "Install with: pip install pydicom"
            ) from exc

        if data.ndim != 2:
            raise ExportError(
                f"DicomExporter expects a 2-D array; got shape {data.shape}"
            )

        u8 = apply_window_level(data, window, level)

        # Build file meta
        sop_uid = generate_uid()
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID    = SecondaryCaptureImageStorage
        file_meta.MediaStorageSOPInstanceUID = sop_uid
        file_meta.TransferSyntaxUID          = ExplicitVRLittleEndian

        ds = FileDataset(
            str(output_path), {},
            file_meta=file_meta,
            preamble=b"\x00" * 128,
        )

        # Patient / study tags
        ds.SOPClassUID         = SecondaryCaptureImageStorage
        ds.SOPInstanceUID      = sop_uid
        ds.PatientName         = patient_name
        ds.PatientID           = "EXPORT"
        ds.StudyInstanceUID    = study_uid or generate_uid()
        ds.SeriesInstanceUID   = generate_uid()
        ds.Modality            = "OT"
        ds.ConversionType      = "WSD"

        # Image tags
        ds.Rows                      = u8.shape[0]
        ds.Columns                   = u8.shape[1]
        ds.BitsAllocated             = 8
        ds.BitsStored                = 8
        ds.HighBit                   = 7
        ds.PixelRepresentation       = 0
        ds.SamplesPerPixel           = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelData                 = u8.tobytes()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        pydicom.dcmwrite(str(output_path), ds)
        log.info("DicomExporter: Secondary Capture → {}", output_path)


# ════════════════════════════════════════════════════════════════════════════
# ExportService — high-level façade
# ════════════════════════════════════════════════════════════════════════════

class ExportService:
    """
    High-level façade that routes export requests to the right exporter.

    Usage
    -----
    svc = ExportService()
    svc.export_slice(volume[50], Path("out/slice.png"), window=400, level=40)
    svc.export_stack(volume, Path("out/stack/"), window=400, level=40)
    svc.export_screenshot(viewer_widget, Path("out/screenshot.png"))
    svc.export_stl(extractor, Path("out/mesh.stl"))
    svc.export_dicom(volume[50], Path("out/sc.dcm"))
    """

    def __init__(self) -> None:
        self._image_exp  = ImageExporter()
        self._stack_exp  = StackExporter()
        self._screen_exp = ScreenshotExporter()
        self._stl_exp    = STLExporter()
        self._dicom_exp  = DicomExporter()

        # Extension → primary exporter mapping
        self._registry: dict[str, IExporter] = {}
        for exp in (
            self._image_exp,
            self._stack_exp,
            self._stl_exp,
            self._dicom_exp,
        ):
            for ext in exp.supported_extensions:
                if ext not in self._registry:
                    self._registry[ext] = exp

    # ── Convenience methods ────────────────────────────────────────────────

    def export_slice(
        self,
        slice_array: np.ndarray,
        output_path: Path,
        window: float = 400.0,
        level: float = 40.0,
        quality: int = 95,
    ) -> None:
        """Export a single HU slice to PNG / JPEG / TIFF / BMP."""
        self._image_exp.export(
            slice_array, output_path,
            window=window, level=level, quality=quality,
        )

    def export_stack(
        self,
        volume: np.ndarray,
        output_dir: Path,
        window: float = 400.0,
        level: float = 40.0,
        extension: str = ".png",
        prefix: str = "slice",
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """Export all slices as a numbered image series."""
        self._stack_exp.export(
            volume, output_dir,
            window=window, level=level,
            extension=extension, prefix=prefix,
            on_progress=on_progress,
        )

    def export_screenshot(self, widget: Any, output_path: Path) -> None:
        """Capture a QWidget as PNG."""
        self._screen_exp.export(widget, output_path)

    def export_stl(
        self, extractor: Any, output_path: Path, binary: bool = True
    ) -> None:
        """Export a Marching Cubes surface as STL or OBJ."""
        self._stl_exp.export(extractor, output_path, binary=binary)

    def export_dicom(
        self,
        slice_array: np.ndarray,
        output_path: Path,
        window: float = 400.0,
        level: float = 40.0,
        patient_name: str = "Anonymous",
        study_uid: str = "",
    ) -> None:
        """Export a slice as a DICOM Secondary Capture."""
        self._dicom_exp.export(
            slice_array, output_path,
            window=window, level=level,
            patient_name=patient_name, study_uid=study_uid,
        )

    def supported_extensions(self) -> list[str]:
        """All file extensions handled by any exporter."""
        return sorted(self._registry.keys())

    def export_stack_async(
        self,
        volume: np.ndarray,
        output_dir: Path,
        window: float = 400.0,
        level: float = 40.0,
        extension: str = ".png",
        prefix: str = "slice",
        on_progress: Optional[Callable[[int, int], None]] = None,
        on_done: Optional[Callable[[Optional[Exception]], None]] = None,
    ) -> threading.Thread:
        """
        Run stack export in a background daemon thread.

        Parameters
        ----------
        on_progress : Optional(current, total) callback — called from the thread.
        on_done     : Optional(exception | None) callback — called on completion.

        Returns the started Thread (for join() if needed).
        """
        def _run() -> None:
            exc: Optional[Exception] = None
            try:
                self.export_stack(
                    volume, output_dir,
                    window=window, level=level,
                    extension=extension, prefix=prefix,
                    on_progress=on_progress,
                )
            except Exception as e:
                exc = e
                log.exception("Stack export error")
            finally:
                if on_done is not None:
                    on_done(exc)

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        return t
