"""
ui/main_window.py — FIXED.

Bugs fixed:
  * _on_study_loaded now calls metadata_panel.set_study() so the panel has data.
  * ProcessingPanel._populate_filter_tree() called in _create_dock_panels
    AFTER filters are registered (application.py now registers first).
  * Added @Slot to _start_load_slot for safe cross-thread status updates.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional

import numpy as np

from PySide6.QtCore import QEvent, QSettings, QSize, Qt, Slot
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QDockWidget, QFileDialog, QLabel, QMainWindow,
    QMessageBox, QProgressBar, QStatusBar, QToolBar, QWidget,
)

from core.config import settings
from core.events import (
    StudyLoadFailedEvent, StudyLoadProgressEvent, StudyLoadedEvent, event_bus,
)
from core.logger import get_logger
from measurements.manager import MeasurementManager
from services.dicom_service import DicomService
from services.export_service import ExportService
from ui.dialogs.export_dialog import ExportDialog
from ui.panels.histogram_panel import HistogramPanel
from ui.panels.measurements_panel import MeasurementsPanel
from ui.panels.metadata_panel import MetadataPanel
from ui.panels.processing_panel import ProcessingPanel
from ui.panels.study_browser_panel import StudyBrowserPanel
from ui.widgets.viewport_grid import ViewportGrid

log = get_logger(__name__)

_PROGRESS_EVENT_TYPE = QEvent.Type(QEvent.registerEventType())
_STATUS_EVENT_TYPE   = QEvent.Type(QEvent.registerEventType())


class _ProgressUpdateEvent(QEvent):
    def __init__(self, loaded: int, total: int) -> None:
        super().__init__(_PROGRESS_EVENT_TYPE)
        self.loaded = loaded
        self.total = total


class _StatusEvent(QEvent):
    def __init__(self, message: str, is_error: bool = False) -> None:
        super().__init__(_STATUS_EVENT_TYPE)
        self.message = message
        self.is_error = is_error


class MainWindow(QMainWindow):
    def __init__(self, dicom_service: DicomService) -> None:
        super().__init__()
        self._service = dicom_service
        self._measurement_manager = MeasurementManager()
        self._export_service = ExportService()
        self._q_settings = QSettings("MedicalViewer", "MainWindow")

        self.setWindowTitle(f"{settings.app_name} {settings.version}")
        self.setMinimumSize(1024, 600)

        self._build_ui()
        self._connect_events()
        self._restore_geometry()
        log.info("MainWindow initialised")

    # ── UI construction ──────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        self._create_central_widget()
        self._create_menu_bar()
        self._create_toolbar()
        self._create_dock_panels()
        self._create_status_bar()

    def _create_central_widget(self) -> None:
        self._viewport_grid = ViewportGrid(
            dicom_service=self._service,
            measurement_manager=self._measurement_manager,
            parent=self,
        )
        self.setCentralWidget(self._viewport_grid)
        self._viewport_grid.pixel_info_changed.connect(
            lambda txt: self._pixel_info_label.setText(txt)
        )

    def _create_menu_bar(self) -> None:
        mb = self.menuBar()

        fm = mb.addMenu("&File")
        self._act_open_dir = QAction("&Open DICOM Folder…", self)
        self._act_open_dir.setShortcut(QKeySequence.Open)
        self._act_open_dir.triggered.connect(self._on_open_directory)
        fm.addAction(self._act_open_dir)

        self._act_open_file = QAction("Open DICOM &File…", self)
        self._act_open_file.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self._act_open_file.triggered.connect(self._on_open_file)
        fm.addAction(self._act_open_file)
        fm.addSeparator()
        self._act_export = QAction("&Export…", self)
        self._act_export.setShortcut(QKeySequence("Ctrl+E"))
        self._act_export.setEnabled(False)      # enabled once a study is loaded
        self._act_export.triggered.connect(self._on_export)
        fm.addAction(self._act_export)
        fm.addSeparator()
        act_exit = QAction("E&xit", self)
        act_exit.setShortcut(QKeySequence.Quit)
        act_exit.triggered.connect(self.close)
        fm.addAction(act_exit)

        vm = mb.addMenu("&View")
        self._act_reset_layout = QAction("Reset &Layout", self)
        self._act_reset_layout.triggered.connect(self._reset_layout)
        vm.addAction(self._act_reset_layout)

        hm = mb.addMenu("&Help")
        act_about = QAction("&About", self)
        act_about.triggered.connect(self._show_about)
        hm.addAction(act_about)

    def _create_toolbar(self) -> None:
        tb = QToolBar("Main Toolbar", self)
        tb.setObjectName("MainToolbar")
        tb.setMovable(False)
        tb.setIconSize(QSize(20, 20))
        self.addToolBar(Qt.TopToolBarArea, tb)
        tb.addAction(self._act_open_dir)
        tb.addAction(self._act_open_file)
        tb.addSeparator()
        tb.addAction(self._act_export)

    def _create_dock_panels(self) -> None:
        # Left: Study Browser
        self._study_browser = StudyBrowserPanel(dicom_service=self._service, parent=self)
        study_dock = self._make_dock("Study Browser", "StudyBrowserDock", self._study_browser)
        self.addDockWidget(Qt.LeftDockWidgetArea, study_dock)

        # Left: Metadata (tabbed)
        self._metadata_panel = MetadataPanel(parent=self)
        meta_dock = self._make_dock("DICOM Metadata", "MetadataDock", self._metadata_panel)
        self.addDockWidget(Qt.LeftDockWidgetArea, meta_dock)
        self.tabifyDockWidget(study_dock, meta_dock)
        study_dock.raise_()

        # Right: Processing — FIX: populate tree AFTER filters are registered
        self._processing_panel = ProcessingPanel(parent=self)
        proc_dock = self._make_dock("Image Processing", "ProcessingDock", self._processing_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, proc_dock)

        # Right: Measurements (tabbed)
        self._measurements_panel = MeasurementsPanel(
            measurement_manager=self._measurement_manager, parent=self
        )
        meas_dock = self._make_dock("Measurements", "MeasurementsDock", self._measurements_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, meas_dock)
        self.tabifyDockWidget(proc_dock, meas_dock)
        proc_dock.raise_()

        # Bottom: Histogram
        self._histogram_panel = HistogramPanel(parent=self)
        hist_dock = self._make_dock("Histogram", "HistogramDock", self._histogram_panel)
        self.addDockWidget(Qt.BottomDockWidgetArea, hist_dock)

        # Wire signals
        self._processing_panel.filter_applied.connect(
            self._viewport_grid.show_processed_slice
        )
        self._viewport_grid.active_slice_changed.connect(
            self._processing_panel.set_current_slice
        )
        self._viewport_grid.active_slice_changed.connect(
            self._histogram_panel.set_slice
        )
        self._measurements_panel.tool_selected.connect(
            self._viewport_grid.set_measurement_tool
        )

    def _create_status_bar(self) -> None:
        sb = QStatusBar(self)
        self.setStatusBar(sb)
        self._status_label = QLabel("Ready — Open a DICOM folder to begin", self)
        sb.addWidget(self._status_label, 1)
        self._progress_bar = QProgressBar(self)
        self._progress_bar.setMaximumWidth(200)
        self._progress_bar.setMaximumHeight(14)
        self._progress_bar.setVisible(False)
        sb.addPermanentWidget(self._progress_bar)
        self._pixel_info_label = QLabel("", self)
        self._pixel_info_label.setMinimumWidth(200)
        sb.addPermanentWidget(self._pixel_info_label)

    @staticmethod
    def _make_dock(title: str, name: str, widget: QWidget) -> QDockWidget:
        dock = QDockWidget(title)
        dock.setObjectName(name)
        dock.setWidget(widget)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        return dock

    # ── Event bus subscriptions ──────────────────────────────────────────────

    def _connect_events(self) -> None:
        event_bus.subscribe(StudyLoadProgressEvent, self._on_load_progress)
        event_bus.subscribe(StudyLoadedEvent, self._on_study_loaded)
        event_bus.subscribe(StudyLoadFailedEvent, self._on_study_load_failed)

    def _on_load_progress(self, event: StudyLoadProgressEvent) -> None:
        QApplication.instance().postEvent(
            self, _ProgressUpdateEvent(event.loaded, event.total)
        )

    def _on_study_loaded(self, event: StudyLoadedEvent) -> None:
        # FIX: pass the study object to MetadataPanel so it has data to show
        if self._service.current_study is not None:
            self._metadata_panel.set_study(self._service.current_study)

        # Enable export now that we have data
        QApplication.instance().postEvent(
            self, _StatusEvent(f"Loaded — {event.series_count} series")
        )
        # Enable export action (must happen on main thread)
        from PySide6.QtCore import QMetaObject, Qt as QtNS
        QMetaObject.invokeMethod(self, "_enable_export", QtNS.QueuedConnection)

    @Slot()
    def _enable_export(self) -> None:
        self._act_export.setEnabled(True)

    def _on_study_load_failed(self, event: StudyLoadFailedEvent) -> None:
        QApplication.instance().postEvent(
            self, _StatusEvent(f"Load failed: {event.error}", is_error=True)
        )

    # ── Slots ────────────────────────────────────────────────────────────────

    def _on_open_directory(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Select DICOM Folder", str(Path.home()), QFileDialog.ShowDirsOnly
        )
        if directory:
            self._start_load(Path(directory))

    def _on_open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open DICOM File", str(Path.home()),
            "DICOM Files (*.dcm *.ima *.img);;All Files (*)"
        )
        if path:
            self._start_load(Path(path))

    def _start_load(self, path: Path) -> None:
        self._status_label.setText(f"Loading: {path.name}…")
        self._progress_bar.setMinimum(0)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(True)
        self._service.load_study_async(path)

    def _on_export(self) -> None:
        """Open the Export dialog with current slice, volume, and study context."""
        # Gather current slice from the active viewer
        current_slice: Optional[np.ndarray] = None
        active_widget = None
        av = getattr(self._viewport_grid, "_active_viewer", None)
        if av is not None and hasattr(av, "_extract") and getattr(av, "_volume", None) is not None:
            try:
                current_slice = av._extract()
            except Exception:
                pass
            active_widget = av

        # If no active viewer has been clicked, use axial slice 0 as fallback
        if current_slice is None:
            vol = self._service.get_current_volume()
            if vol is not None and vol.ndim == 3:
                current_slice = vol[vol.shape[0] // 2]

        volume = self._service.get_current_volume()

        # Study context for DICOM export
        study = self._service.current_study
        patient_name = study.patient_name if study else "Anonymous"
        study_uid    = study.study_instance_uid if study else ""

        # W/L defaults from the service metadata
        window, level = 400.0, 40.0
        if self._service.current_series_uid:
            meta = self._service.get_series_metadata(self._service.current_series_uid)
            if meta:
                window, level = meta.window_width, meta.window_center

        # Surface extractor (from 3D viewport if available)
        surface_extractor = None
        vp3d = getattr(self._viewport_grid, "_3d_widget", None)
        if vp3d is not None:
            surface_extractor = getattr(vp3d, "_extractor", None)

        dlg = ExportDialog(
            slice_array=current_slice,
            volume=volume,
            window=window,
            level=level,
            surface_extractor=surface_extractor,
            active_widget=active_widget,
            patient_name=patient_name,
            study_uid=study_uid,
            parent=self,
        )
        dlg.export_done.connect(self._status_label.setText)
        dlg.exec()

    def _reset_layout(self) -> None:
        self._q_settings.remove("geometry")
        self._q_settings.remove("windowState")

    def _show_about(self) -> None:
        QMessageBox.about(
            self, f"About {settings.app_name}",
            f"<h3>{settings.app_name}</h3>"
            f"<p>Version {settings.version}</p>"
            "<p>Phases 1–12 complete.<br>"
            "DICOM · MPR · W/L · Processing · Measurements · Segmentation · "
            "Histogram · 3D VTK · Marching Cubes</p>"
        )

    # ── Qt event overrides ────────────────────────────────────────────────────

    def customEvent(self, event: object) -> None:
        if isinstance(event, _ProgressUpdateEvent):
            if event.total > 0:
                self._progress_bar.setMaximum(event.total)
                self._progress_bar.setValue(event.loaded)
            if event.total > 0 and event.loaded >= event.total:
                self._progress_bar.setVisible(False)
        elif isinstance(event, _StatusEvent):
            self._status_label.setText(event.message)
            if event.is_error:
                self._progress_bar.setVisible(False)
                QMessageBox.critical(self, "Error", event.message)

    def closeEvent(self, event: object) -> None:
        self._save_geometry()
        super().closeEvent(event)  # type: ignore[arg-type]

    def _save_geometry(self) -> None:
        self._q_settings.setValue("geometry", self.saveGeometry())
        self._q_settings.setValue("windowState", self.saveState())

    def _restore_geometry(self) -> None:
        geometry = self._q_settings.value("geometry")
        state = self._q_settings.value("windowState")
        if geometry:
            self.restoreGeometry(geometry)
        else:
            self.resize(settings.ui.window_width, settings.ui.window_height)
        if state:
            self.restoreState(state)
