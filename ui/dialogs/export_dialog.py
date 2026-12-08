"""
ui/dialogs/export_dialog.py
============================
Export dialog — lets the user pick format, destination, and options,
then delegates to ExportService.

Tabs
----
  Single Slice   — current slice  → PNG / JPEG / TIFF / BMP
  Image Stack    — full volume    → numbered files
  Surface (3D)   — mesh          → STL or OBJ
  DICOM SC       — slice          → DICOM Secondary Capture
  Screenshot     — active viewer  → PNG

All heavy I/O (stack export) runs in a background thread.
Thread-safe UI updates use postEvent / customEvent.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QEvent, Qt, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QComboBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.logger import get_logger
from dicom.volume_builder import apply_window_level
from services.export_service import ExportService

log = get_logger(__name__)

_IMAGE_FORMATS = ["PNG", "JPEG", "TIFF", "BMP"]
_EXT_MAP       = {"PNG": ".png", "JPEG": ".jpg", "TIFF": ".tiff", "BMP": ".bmp"}

# ── Thread-safe custom Qt events ─────────────────────────────────────────────
_PROG_TYPE = QEvent.Type(QEvent.registerEventType())
_DONE_TYPE = QEvent.Type(QEvent.registerEventType())


class _ProgressEvent(QEvent):
    def __init__(self, current: int, total: int) -> None:
        super().__init__(_PROG_TYPE)
        self.current = current
        self.total   = total


class _DoneEvent(QEvent):
    def __init__(self, error: Optional[Exception]) -> None:
        super().__init__(_DONE_TYPE)
        self.error = error


# ── Small helper widgets ──────────────────────────────────────────────────────

class _PathRow(QWidget):
    """[Text edit] [Browse…] row for picking a file or directory."""

    def __init__(
        self,
        placeholder: str = "Output path…",
        is_dir: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._is_dir = is_dir
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._edit = QLineEdit()
        self._edit.setPlaceholderText(placeholder)
        layout.addWidget(self._edit)
        btn = QPushButton("Browse…")
        btn.setMaximumWidth(72)
        btn.clicked.connect(self._browse)
        layout.addWidget(btn)

    def _browse(self) -> None:
        if self._is_dir:
            path = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Save File", "", "All Files (*)")
        if path:
            self._edit.setText(path)

    def path(self) -> Optional[Path]:
        text = self._edit.text().strip()
        return Path(text) if text else None

    def set_path(self, p: Path) -> None:
        self._edit.setText(str(p))


class _Preview(QLabel):
    """Small greyscale preview thumbnail of the current slice."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(200, 200)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background:#000; border:1px solid #333;")
        self.setText("No slice")

    def update_slice(self, array: np.ndarray, window: float, level: float) -> None:
        u8 = apply_window_level(array, window, level)
        h, w = u8.shape
        # downscale to fit 200×200
        import cv2
        scale = min(200 / w, 200 / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(u8, (nw, nh), interpolation=cv2.INTER_LINEAR)
        qimg = QImage(
            resized.data, nw, nh, nw, QImage.Format_Grayscale8
        ).copy()
        self.setPixmap(QPixmap.fromImage(qimg))


# ── Individual tab widgets ────────────────────────────────────────────────────

class _SliceTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QFormLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.fmt_combo = QComboBox()
        for f in _IMAGE_FORMATS:
            self.fmt_combo.addItem(f)
        layout.addRow("Format:", self.fmt_combo)
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setValue(95)
        self.quality_spin.setToolTip("JPEG quality (ignored for lossless formats)")
        layout.addRow("JPEG quality:", self.quality_spin)
        self.path_row = _PathRow("slice_export.png")
        layout.addRow("Output file:", self.path_row)


class _StackTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QFormLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.fmt_combo = QComboBox()
        for f in _IMAGE_FORMATS:
            self.fmt_combo.addItem(f)
        layout.addRow("Format:", self.fmt_combo)
        self.prefix_edit = QLineEdit("slice")
        layout.addRow("Filename prefix:", self.prefix_edit)
        self.path_row = _PathRow("Select output folder…", is_dir=True)
        layout.addRow("Output folder:", self.path_row)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addRow("Progress:", self.progress)


class _SurfaceTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QFormLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(["STL (binary)", "STL (ASCII)", "OBJ"])
        layout.addRow("Format:", self.fmt_combo)
        self.path_row = _PathRow("surface.stl")
        layout.addRow("Output file:", self.path_row)
        note = QLabel(
            "Extract a surface in the 3D viewer first.\n"
            "Binary STL is recommended for 3D printing."
        )
        note.setStyleSheet("color:#808080; font-size:9pt;")
        note.setWordWrap(True)
        layout.addRow("", note)


class _DicomTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QFormLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.patient_edit = QLineEdit("Anonymous")
        layout.addRow("Patient name:", self.patient_edit)
        self.path_row = _PathRow("secondary_capture.dcm")
        layout.addRow("Output file:", self.path_row)
        note = QLabel(
            "Exports the current slice as a DICOM Secondary Capture.\n"
            "Original metadata tags are NOT copied in this implementation."
        )
        note.setStyleSheet("color:#808080; font-size:9pt;")
        note.setWordWrap(True)
        layout.addRow("", note)


class _ScreenshotTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QFormLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.path_row = _PathRow("screenshot.png")
        layout.addRow("Output file:", self.path_row)
        note = QLabel(
            "Captures the currently active MPR viewer as a PNG.\n"
            "Click a viewer to make it active before exporting."
        )
        note.setStyleSheet("color:#808080; font-size:9pt;")
        note.setWordWrap(True)
        layout.addRow("", note)


# ── Main dialog ───────────────────────────────────────────────────────────────

class ExportDialog(QDialog):
    """
    Modal export dialog with five format tabs and a slice preview.

    Parameters
    ----------
    slice_array      : Current 2-D HU slice (for preview and single-slice export).
    volume           : Full 3-D volume (for stack export).
    window / level   : Current W/L values.
    surface_extractor: SurfaceExtractor instance (or None).
    active_widget    : QWidget to screenshot (or None).
    patient_name     : Default patient name for DICOM export.
    study_uid        : Study UID for DICOM export.
    """

    export_done = Signal(str)   # emits a brief status message

    def __init__(
        self,
        slice_array: Optional[np.ndarray] = None,
        volume: Optional[np.ndarray] = None,
        window: float = 400.0,
        level: float = 40.0,
        surface_extractor: Optional[Any] = None,
        active_widget: Optional[Any] = None,
        patient_name: str = "Anonymous",
        study_uid: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._slice  = slice_array
        self._volume = volume
        self._window = window
        self._level  = level
        self._surface_extractor = surface_extractor
        self._active_widget     = active_widget
        self._patient_name      = patient_name
        self._study_uid         = study_uid
        self._svc               = ExportService()

        self.setWindowTitle("Export — Medical Viewer")
        self.setMinimumWidth(540)
        self.setModal(True)
        self._build_ui()

    # ── Build UI ───────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        # ── Top row: preview + info ──
        top = QHBoxLayout()
        self._preview = _Preview()
        if self._slice is not None:
            self._preview.update_slice(self._slice, self._window, self._level)
        top.addWidget(self._preview)

        info_lines: list[str] = []
        if self._slice is not None:
            info_lines.append(
                f"Slice: {self._slice.shape[1]} × {self._slice.shape[0]} px"
            )
            info_lines.append(f"W: {self._window:.0f}  L: {self._level:.0f} HU")
        if self._volume is not None:
            s = self._volume.shape
            info_lines.append(f"Volume: {s[0]} × {s[1]} × {s[2]} voxels")
        if self._surface_extractor is not None:
            try:
                stats = self._surface_extractor.get_surface_stats()
                n = stats.get("triangles", 0)
                if n:
                    info_lines.append(f"Surface: {n:,} triangles")
            except Exception:
                pass

        info_lbl = QLabel("\n".join(info_lines) if info_lines else "No data loaded")
        info_lbl.setStyleSheet("color:#A0A0A0; font-size:9pt;")
        info_lbl.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        top.addWidget(info_lbl, 1)
        root.addLayout(top)

        # ── Tabs ──
        self._tabs = QTabWidget()
        self._slice_tab   = _SliceTab()
        self._stack_tab   = _StackTab()
        self._surface_tab = _SurfaceTab()
        self._dicom_tab   = _DicomTab()
        self._screen_tab  = _ScreenshotTab()
        self._dicom_tab.patient_edit.setText(self._patient_name)

        self._tabs.addTab(self._slice_tab,   "Single Slice")
        self._tabs.addTab(self._stack_tab,   "Image Stack")
        self._tabs.addTab(self._surface_tab, "Surface (3D)")
        self._tabs.addTab(self._dicom_tab,   "DICOM SC")
        self._tabs.addTab(self._screen_tab,  "Screenshot")
        root.addWidget(self._tabs)

        # ── Status label ──
        self._status_lbl = QLabel("")
        self._status_lbl.setStyleSheet("font-size:9pt;")
        root.addWidget(self._status_lbl)

        # ── Buttons ──
        btn_box = QDialogButtonBox()
        self._btn_export = QPushButton("Export")
        self._btn_export.setDefault(True)
        self._btn_export.clicked.connect(self._on_export)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.reject)
        btn_box.addButton(self._btn_export, QDialogButtonBox.AcceptRole)
        btn_box.addButton(btn_close,        QDialogButtonBox.RejectRole)
        root.addWidget(btn_box)

    # ── Export dispatch ────────────────────────────────────────────────────

    def _on_export(self) -> None:
        idx = self._tabs.currentIndex()
        handlers = [
            self._export_slice,
            self._export_stack,
            self._export_surface,
            self._export_dicom,
            self._export_screenshot,
        ]
        if 0 <= idx < len(handlers):
            handlers[idx]()

    # ── Individual exporters ───────────────────────────────────────────────

    def _export_slice(self) -> None:
        if self._slice is None:
            return self._status("No slice loaded.", error=True)
        path = self._slice_tab.path_row.path()
        if not path:
            return self._status("Please specify an output file.", error=True)
        ext = _EXT_MAP[self._slice_tab.fmt_combo.currentText()]
        if not path.suffix:
            path = path.with_suffix(ext)
        try:
            self._svc.export_slice(
                self._slice, path,
                window=self._window, level=self._level,
                quality=self._slice_tab.quality_spin.value(),
            )
            self._status(f"Saved: {path.name}")
        except Exception as exc:
            self._status(str(exc), error=True)

    def _export_stack(self) -> None:
        if self._volume is None:
            return self._status("No volume loaded.", error=True)
        path = self._stack_tab.path_row.path()
        if not path:
            return self._status("Please select an output folder.", error=True)

        ext    = _EXT_MAP[self._stack_tab.fmt_combo.currentText()]
        prefix = self._stack_tab.prefix_edit.text() or "slice"

        prog = self._stack_tab.progress
        prog.setMaximum(self._volume.shape[0])
        prog.setValue(0)
        prog.setVisible(True)
        self._btn_export.setEnabled(False)

        def _progress(cur: int, tot: int) -> None:
            from PySide6.QtWidgets import QApplication
            QApplication.instance().postEvent(self, _ProgressEvent(cur, tot))

        def _done(exc: Optional[Exception]) -> None:
            from PySide6.QtWidgets import QApplication
            QApplication.instance().postEvent(self, _DoneEvent(exc))

        self._svc.export_stack_async(
            self._volume, path,
            window=self._window, level=self._level,
            extension=ext, prefix=prefix,
            on_progress=_progress,
            on_done=_done,
        )

    def _export_surface(self) -> None:
        if self._surface_extractor is None:
            return self._status(
                "No surface extracted. Use the 3D viewer first.", error=True
            )
        path = self._surface_tab.path_row.path()
        if not path:
            return self._status("Please specify an output file.", error=True)

        fmt    = self._surface_tab.fmt_combo.currentText()
        binary = fmt != "STL (ASCII)"
        ext    = ".obj" if "OBJ" in fmt else ".stl"
        if path.suffix.lower() not in (".stl", ".obj"):
            path = path.with_suffix(ext)
        try:
            self._svc.export_stl(self._surface_extractor, path, binary=binary)
            self._status(f"Surface saved: {path.name}")
        except Exception as exc:
            self._status(str(exc), error=True)

    def _export_dicom(self) -> None:
        if self._slice is None:
            return self._status("No slice loaded.", error=True)
        path = self._dicom_tab.path_row.path()
        if not path:
            return self._status("Please specify an output file.", error=True)
        if not path.suffix:
            path = path.with_suffix(".dcm")
        try:
            self._svc.export_dicom(
                self._slice, path,
                window=self._window, level=self._level,
                patient_name=self._dicom_tab.patient_edit.text(),
                study_uid=self._study_uid,
            )
            self._status(f"DICOM saved: {path.name}")
        except Exception as exc:
            self._status(str(exc), error=True)

    def _export_screenshot(self) -> None:
        if self._active_widget is None:
            return self._status("No active viewer widget.", error=True)
        path = self._screen_tab.path_row.path()
        if not path:
            return self._status("Please specify an output file.", error=True)
        if not path.suffix:
            path = path.with_suffix(".png")
        try:
            self._svc.export_screenshot(self._active_widget, path)
            self._status(f"Screenshot saved: {path.name}")
        except Exception as exc:
            self._status(str(exc), error=True)

    # ── Helpers ────────────────────────────────────────────────────────────

    def _status(self, msg: str, error: bool = False) -> None:
        colour = "#FF6B6B" if error else "#4ECDC4"
        self._status_lbl.setStyleSheet(f"color:{colour}; font-size:9pt;")
        self._status_lbl.setText(msg)
        if error:
            log.warning("ExportDialog: {}", msg)
        else:
            log.info("ExportDialog: {}", msg)
        self.export_done.emit(msg)

    # ── Thread-safe custom events ──────────────────────────────────────────

    def customEvent(self, event: object) -> None:
        if isinstance(event, _ProgressEvent):
            self._stack_tab.progress.setMaximum(event.total)
            self._stack_tab.progress.setValue(event.current)
        elif isinstance(event, _DoneEvent):
            self._stack_tab.progress.setVisible(False)
            self._btn_export.setEnabled(True)
            if event.error is None:
                self._status(
                    f"Stack exported: {self._volume.shape[0]} slices"
                    if self._volume is not None else "Stack export complete."
                )
            else:
                self._status(str(event.error), error=True)
