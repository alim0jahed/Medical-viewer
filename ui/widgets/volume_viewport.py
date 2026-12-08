"""
ui/widgets/volume_viewport.py
==============================
Qt widget that hosts the VTK render window for interactive 3D volume rendering.

Architecture
------------
  QVTKRenderWindowInteractor (from vtkmodules.qt.QVTKRenderWindowInteractor)
       │
  vtkGenericOpenGLRenderWindow
       │
  VolumeRenderer  (our GPU ray-casting pipeline)

This widget replaces the "3D placeholder" QLabel in ViewportGrid.

Controls (mouse / keyboard)
---------------------------
  Left-drag    → Rotate
  Middle-drag  → Pan
  Right-drag   → Zoom
  Scroll wheel → Zoom
  'r'          → Reset camera
  'f'          → Toggle fullscreen
  's'          → Surface rendering (wireframe overlay)

Signals
-------
  render_complete()          — emitted after each VTK render pass
  surface_extracted(dict)    — statistics from the last surface extraction
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.events import SeriesSelectedEvent, event_bus
from core.logger import get_logger
from rendering.transfer_functions import preset_names
from services.dicom_service import DicomService

log = get_logger(__name__)

try:
    import vtk
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    from rendering.volume_renderer import VolumeRenderer
    from rendering.surface_extractor import SurfaceExtractor
    VTK_AVAILABLE = True
except Exception as exc:
    VTK_AVAILABLE = False
    log.warning("VTK not available for 3D rendering: {}", exc)


class VolumeViewport(QWidget):
    """
    3D volume rendering viewport widget.

    Replaces the placeholder QLabel in ViewportGrid when VTK is available.

    Parameters
    ----------
    dicom_service : DicomService
        Shared service used to retrieve the current volume.
    """

    render_complete    = Signal()
    surface_extracted  = Signal(dict)

    def __init__(
        self,
        dicom_service: DicomService,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = dicom_service
        self._renderer: Optional["VolumeRenderer"] = None
        self._extractor: Optional["SurfaceExtractor"] = None
        self._surface_actor: Optional["vtk.vtkActor"] = None
        self._volume_loaded = False

        self._build_ui()
        self._connect_events()

    # ── UI construction ──────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        if VTK_AVAILABLE:
            self._build_vtk_widget(root)
        else:
            root.addWidget(self._make_fallback_label())

        self._build_controls(root)

    def _build_vtk_widget(self, root: QVBoxLayout) -> None:
        """Embed the VTK render window inside this widget."""
        self._vtk_widget = QVTKRenderWindowInteractor(self)
        self._vtk_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._vtk_widget.setMinimumHeight(200)
        root.addWidget(self._vtk_widget, 1)

        render_window = self._vtk_widget.GetRenderWindow()
        render_window.SetMultiSamples(4)   # anti-aliasing

        self._renderer = VolumeRenderer(render_window)
        self._extractor = SurfaceExtractor()

        # Set up trackball interactor style
        style = vtk.vtkInteractorStyleTrackballCamera()
        self._vtk_widget.GetRenderWindow().GetInteractor().SetInteractorStyle(style)
        self._vtk_widget.Initialize()
        self._vtk_widget.Start()

    def _make_fallback_label(self) -> QLabel:
        lbl = QLabel(
            "3D Volume Renderer\n\nVTK not available.\nRun: pip install vtk",
            self,
        )
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet(
            "QLabel{background:#000;color:#505050;font-size:14pt;border:2px solid #333;}"
        )
        return lbl

    def _build_controls(self, root: QVBoxLayout) -> None:
        """Build the toolbar below the 3D viewport."""
        ctrl = QWidget()
        ctrl.setMaximumHeight(90)
        ctrl_layout = QVBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(4, 4, 4, 4)
        ctrl_layout.setSpacing(4)

        # Row 1: Preset selector + Reset button
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Preset:"))
        self._preset_combo = QComboBox()
        for name in preset_names():
            self._preset_combo.addItem(name)
        self._preset_combo.currentTextChanged.connect(self._on_preset_changed)
        row1.addWidget(self._preset_combo)

        self._btn_reset = QPushButton("Reset Camera")
        self._btn_reset.clicked.connect(self._on_reset_camera)
        row1.addWidget(self._btn_reset)
        ctrl_layout.addLayout(row1)

        # Row 2: Surface extraction controls
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Iso (HU):"))
        self._iso_spin = QDoubleSpinBox()
        self._iso_spin.setRange(-1024, 3071)
        self._iso_spin.setValue(300.0)
        self._iso_spin.setSingleStep(10.0)
        self._iso_spin.setMaximumWidth(90)
        row2.addWidget(self._iso_spin)

        self._btn_surface = QPushButton("Extract Surface")
        self._btn_surface.clicked.connect(self._on_extract_surface)
        row2.addWidget(self._btn_surface)

        self._btn_clear_surface = QPushButton("Clear Surface")
        self._btn_clear_surface.clicked.connect(self._on_clear_surface)
        row2.addWidget(self._btn_clear_surface)

        self._surface_stats_label = QLabel("")
        self._surface_stats_label.setStyleSheet("color: #A0A0A0; font-size: 9pt;")
        row2.addWidget(self._surface_stats_label, 1)
        ctrl_layout.addLayout(row2)

        root.addWidget(ctrl)

    # ── Events ────────────────────────────────────────────────────────────────

    def _connect_events(self) -> None:
        event_bus.subscribe(SeriesSelectedEvent, self._on_series_selected)

    def _on_series_selected(self, _event: SeriesSelectedEvent) -> None:
        """Load new volume when series selection changes."""
        from PySide6.QtCore import QMetaObject, Qt as QtNS
        QMetaObject.invokeMethod(self, "_load_volume", QtNS.QueuedConnection)

    # ── Slots ─────────────────────────────────────────────────────────────────

    def _load_volume(self) -> None:
        """Retrieve volume from DicomService and upload to VTK."""
        if not VTK_AVAILABLE or self._renderer is None:
            return

        volume = self._service.get_current_volume()
        if volume is None:
            return

        series_uid = self._service.current_series_uid
        meta = self._service.get_series_metadata(series_uid) if series_uid else None
        spacing = (1.0, 1.0, 1.0)
        if meta:
            spacing = (
                meta.slice_spacing,
                meta.pixel_spacing.row,
                meta.pixel_spacing.column,
            )

        # Upload in a thread so the UI stays responsive during large transfers
        def _upload() -> None:
            try:
                self._renderer.set_volume(volume, spacing=spacing)
                self._volume_loaded = True
                log.info("3D volume uploaded to VTK renderer")
            except Exception:
                log.exception("Failed to upload volume to VTK renderer")

        threading.Thread(target=_upload, daemon=True, name="vtk_upload").start()

    def _on_preset_changed(self, name: str) -> None:
        if self._renderer and self._volume_loaded:
            self._renderer.apply_preset_by_name(name)

    def _on_reset_camera(self) -> None:
        if self._renderer:
            self._renderer.reset_camera()
            self._renderer.render()

    def _on_extract_surface(self) -> None:
        """Run Marching Cubes in a background thread."""
        if not VTK_AVAILABLE or self._extractor is None or self._renderer is None:
            return

        volume = self._service.get_current_volume()
        if volume is None:
            log.warning("No volume loaded — cannot extract surface")
            return

        series_uid = self._service.current_series_uid
        meta = self._service.get_series_metadata(series_uid) if series_uid else None
        spacing = (1.0, 1.0, 1.0)
        if meta:
            spacing = (meta.slice_spacing, meta.pixel_spacing.row, meta.pixel_spacing.column)

        iso_value = self._iso_spin.value()
        self._btn_surface.setEnabled(False)
        self._surface_stats_label.setText("Extracting…")

        def _extract() -> None:
            try:
                self._extractor.extract(volume, iso_value=iso_value, spacing=spacing)
                stats = self._extractor.get_surface_stats()
                from PySide6.QtCore import QMetaObject, Qt as QtNS
                from PySide6.QtWidgets import QApplication
                QApplication.instance().postEvent(
                    self, _SurfaceReadyEvent(stats)
                )
            except Exception:
                log.exception("Surface extraction failed")
                from PySide6.QtCore import QMetaObject, Qt as QtNS
                from PySide6.QtWidgets import QApplication
                QApplication.instance().postEvent(
                    self, _SurfaceReadyEvent({})
                )

        threading.Thread(target=_extract, daemon=True, name="marching_cubes").start()

    def _on_clear_surface(self) -> None:
        """Remove the surface mesh from the renderer."""
        if self._surface_actor and VTK_AVAILABLE and self._renderer:
            try:
                self._renderer._renderer.RemoveActor(self._surface_actor)
                self._surface_actor = None
                self._renderer.render()
                self._surface_stats_label.setText("")
            except Exception:
                log.exception("Failed to clear surface actor")

    def _show_surface_in_renderer(self, stats: dict) -> None:
        """Called on Qt thread after surface extraction completes."""
        self._btn_surface.setEnabled(True)

        if not stats:
            self._surface_stats_label.setText("Extraction failed.")
            return

        # Remove previous surface actor if any
        if self._surface_actor and self._renderer:
            self._renderer._renderer.RemoveActor(self._surface_actor)

        try:
            actor = self._extractor.build_actor()
            self._renderer._renderer.AddActor(actor)
            self._surface_actor = actor
            self._renderer.render()
        except Exception:
            log.exception("Failed to add surface actor to renderer")

        n_tri = stats.get("triangles", 0)
        vol_cm3 = stats.get("volume_mm3", 0.0) / 1000.0
        self._surface_stats_label.setText(
            f"{n_tri:,} triangles  |  Vol: {vol_cm3:.1f} cm³"
        )
        self.surface_extracted.emit(stats)

    # ── Qt event override ─────────────────────────────────────────────────────

    def customEvent(self, event: object) -> None:
        if isinstance(event, _SurfaceReadyEvent):
            self._show_surface_in_renderer(event.stats)

    # ── Export API ────────────────────────────────────────────────────────────

    def export_surface_stl(self, path: "Path") -> None:
        """Export the last extracted surface as STL."""
        if self._extractor:
            self._extractor.export_stl(path)

    def export_surface_obj(self, path: "Path") -> None:
        """Export the last extracted surface as OBJ."""
        if self._extractor:
            self._extractor.export_obj(path)


# ── Internal custom Qt event ─────────────────────────────────────────────────
from PySide6.QtCore import QEvent  # noqa: E402

_SURFACE_READY_TYPE = QEvent.Type(QEvent.registerEventType())


class _SurfaceReadyEvent(QEvent):
    def __init__(self, stats: dict) -> None:
        super().__init__(_SURFACE_READY_TYPE)
        self.stats = stats
