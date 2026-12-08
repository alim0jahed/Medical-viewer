"""
ui/widgets/viewport_grid.py — FIXED.

Bugs fixed:
  * Added @Slot() to _load_series so QMetaObject.invokeMethod works.
"""

from __future__ import annotations
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import QLabel, QSplitter, QVBoxLayout, QWidget

from core.events import SeriesSelectedEvent, event_bus
from core.logger import get_logger
from measurements.manager import MeasurementManager
from services.dicom_service import DicomService
from ui.widgets.slice_viewer import SliceViewerWidget

log = get_logger(__name__)


class ViewportGrid(QWidget):
    pixel_info_changed   = Signal(str)
    active_slice_changed = Signal(object)

    def __init__(
        self,
        dicom_service: DicomService,
        measurement_manager: MeasurementManager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = dicom_service
        self._measurement_manager = measurement_manager
        self._active_viewer: Optional[SliceViewerWidget] = None
        self._build_ui()
        self._connect_events()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        vsplit = QSplitter(Qt.Vertical, self)
        vsplit.setHandleWidth(3)
        root.addWidget(vsplit)

        top = QSplitter(Qt.Horizontal)
        top.setHandleWidth(3)
        self._axial   = SliceViewerWidget("axial",   self._service, self._measurement_manager, top)
        self._coronal = SliceViewerWidget("coronal", self._service, self._measurement_manager, top)
        top.addWidget(self._axial)
        top.addWidget(self._coronal)
        top.setSizes([500, 500])

        bot = QSplitter(Qt.Horizontal)
        bot.setHandleWidth(3)
        self._sagittal = SliceViewerWidget("sagittal", self._service, self._measurement_manager, bot)
        self._3d_widget = self._make_3d_widget(bot)
        bot.addWidget(self._sagittal)
        bot.addWidget(self._3d_widget)
        bot.setSizes([500, 500])

        vsplit.addWidget(top)
        vsplit.addWidget(bot)
        vsplit.setSizes([450, 450])

        for v in self._viewers():
            v.pixel_info_changed.connect(self.pixel_info_changed)
            v.became_active.connect(self._on_viewer_active)
            v.slice_rendered.connect(self.active_slice_changed)

    def _make_3d_widget(self, parent: QWidget) -> QWidget:
        try:
            from ui.widgets.volume_viewport import VolumeViewport
            vp = VolumeViewport(dicom_service=self._service, parent=parent)
            log.info("VolumeViewport (VTK) created")
            return vp
        except Exception as exc:
            log.warning("VolumeViewport unavailable: {}", exc)
            lbl = QLabel("3D Volume Renderer\n(VTK unavailable)", parent)
            lbl.setObjectName("SliceViewer")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("QLabel{background:#000;color:#404040;font-size:14pt;border:2px solid #333;}")
            return lbl

    def _viewers(self) -> list[SliceViewerWidget]:
        return [self._axial, self._coronal, self._sagittal]

    def _connect_events(self) -> None:
        event_bus.subscribe(SeriesSelectedEvent, self._on_series_selected)

    def _on_series_selected(self, _e: SeriesSelectedEvent) -> None:
        from PySide6.QtCore import QMetaObject, Qt as QtNS
        QMetaObject.invokeMethod(self, "_load_series", QtNS.QueuedConnection)

    @Slot()
    def _load_series(self) -> None:
        """Load volume into all viewers. MUST be @Slot for invokeMethod."""
        volume = self._service.get_current_volume()
        if volume is None:
            log.warning("_load_series: get_current_volume() returned None")
            return

        series_uid = self._service.current_series_uid
        meta = self._service.get_series_metadata(series_uid) if series_uid else None
        spacing = (1.0, 1.0, 1.0)
        window, level = 400.0, 40.0
        if meta:
            spacing = (meta.slice_spacing, meta.pixel_spacing.row, meta.pixel_spacing.column)
            window, level = meta.window_width, meta.window_center

        for v in self._viewers():
            v.set_volume(volume, spacing=spacing, window=window, level=level)

        log.info("All 3 viewers updated with volume shape={}", volume.shape)

    def set_window_level(self, window: float, level: float) -> None:
        for v in self._viewers():
            v.set_window_level(window, level)

    def show_processed_slice(self, image: np.ndarray) -> None:
        if self._active_viewer:
            self._active_viewer.show_overlay(image)

    def set_measurement_tool(self, tool_name: str) -> None:
        for v in self._viewers():
            v.set_measurement_tool(tool_name)

    def _on_viewer_active(self, viewer: object) -> None:
        self._active_viewer = viewer  # type: ignore[assignment]
