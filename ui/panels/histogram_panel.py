"""
ui/panels/histogram_panel.py — FIXED.

Bugs fixed:
  * Added @Slot() to _redraw and _update_stats.
"""

from __future__ import annotations
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import QGroupBox, QLabel, QSizePolicy, QVBoxLayout, QWidget

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from core.events import SeriesSelectedEvent, WindowLevelChangedEvent, event_bus
from core.logger import get_logger
from visualization.histogram import HistogramData, compute_histogram

log = get_logger(__name__)


class HistogramCanvas(FigureCanvas):
    def __init__(self, parent: QWidget | None = None) -> None:
        self._fig = Figure(figsize=(3.0, 2.0), dpi=90, tight_layout=True)
        self._fig.patch.set_facecolor("#1A1A1A")
        self._ax = self._fig.add_subplot(111)
        self._style_axes()
        super().__init__(self._fig)
        if parent:
            self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumHeight(180)
        self.setMaximumHeight(220)

    def _style_axes(self) -> None:
        ax = self._ax
        ax.set_facecolor("#111111")
        ax.tick_params(colors="#808080", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#404040")
        ax.set_xlabel("HU", fontsize=7, color="#808080")
        ax.set_ylabel("Count", fontsize=7, color="#808080")

    def plot(self, hist: HistogramData, window: float, level: float) -> None:
        ax = self._ax
        ax.cla()
        self._style_axes()
        width = float(hist.bin_edges[1] - hist.bin_edges[0])
        ax.bar(hist.bin_centres, hist.counts, width=width, color="#4A90D9", alpha=0.75, linewidth=0)
        lo = level - window / 2.0
        hi = level + window / 2.0
        ax.axvspan(lo, hi, alpha=0.18, color="#FF9900")
        ax.axvline(level, color="#FF9900", linewidth=0.8, linestyle="--")
        ax.set_xlim(float(hist.bin_edges[0]), float(hist.bin_edges[-1]))
        self._fig.canvas.draw_idle()


class HistogramPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._current_slice: Optional[np.ndarray] = None
        self._window: float = 400.0
        self._level: float = 40.0
        self._hist: Optional[HistogramData] = None
        self._build_ui()
        self._connect_events()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        header = QLabel("HISTOGRAM")
        header.setObjectName("PanelHeader")
        root.addWidget(header)
        self._canvas = HistogramCanvas(self)
        root.addWidget(self._canvas)
        stats_box = QGroupBox("Statistics")
        sl = QVBoxLayout(stats_box)
        sl.setContentsMargins(6, 4, 6, 4)
        self._stats_label = QLabel("Load a DICOM study to see statistics.")
        self._stats_label.setWordWrap(True)
        self._stats_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._stats_label.setStyleSheet("font-size: 9pt; color: #A0A0A0;")
        sl.addWidget(self._stats_label)
        root.addWidget(stats_box)
        root.addStretch()

    def _connect_events(self) -> None:
        event_bus.subscribe(WindowLevelChangedEvent, self._on_wl_changed)
        event_bus.subscribe(SeriesSelectedEvent, self._on_series_changed)

    def set_slice(self, image: object) -> None:
        """Called by ViewportGrid when active slice changes."""
        if not isinstance(image, np.ndarray):
            return
        self._current_slice = image
        self._recompute()

    def set_window_level(self, window: float, level: float) -> None:
        self._window = window
        self._level = level
        self._redraw()

    def _on_wl_changed(self, event: WindowLevelChangedEvent) -> None:
        self._window = event.window
        self._level = event.level
        from PySide6.QtCore import QMetaObject, Qt as QtNS
        QMetaObject.invokeMethod(self, "_redraw", QtNS.QueuedConnection)

    def _on_series_changed(self, _event: SeriesSelectedEvent) -> None:
        self._current_slice = None
        self._hist = None
        self._stats_label.setText("Load a series to see statistics.")

    def _recompute(self) -> None:
        if self._current_slice is None:
            return
        self._hist = compute_histogram(self._current_slice, n_bins=200)
        self._redraw()
        self._update_stats()

    @Slot()
    def _redraw(self) -> None:
        """Redraw histogram canvas. MUST be @Slot for invokeMethod."""
        if self._hist is None:
            return
        self._canvas.plot(self._hist, self._window, self._level)

    @Slot()
    def _update_stats(self) -> None:
        if self._hist is None:
            return
        h = self._hist
        self._stats_label.setText(
            f"<b>Mean:</b> {h.mean:.1f} HU &nbsp;&nbsp; <b>Std:</b> {h.std:.1f} HU<br>"
            f"<b>Min:</b> {h.minimum:.0f} HU &nbsp;&nbsp; <b>Max:</b> {h.maximum:.0f} HU<br>"
            f"<b>Median:</b> {h.median:.1f} HU<br>"
            f"<b>Peak:</b> {h.peak_hu:.0f} HU<br>"
            f"<b>Pixels:</b> {h.total_pixels:,}"
        )
