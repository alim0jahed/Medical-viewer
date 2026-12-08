"""
ui/panels/processing_panel.py
==============================
Image Processing toolbox dock panel.

Layout
------
┌─ PROCESSING ────────────────────────────────┐
│ [Filter tree by category]                   │
│   ▸ Contrast                                │
│     ○ Brightness                            │
│     ○ CLAHE  …                              │
│   ▸ Noise Reduction …                       │
├─────────────────────────────────────────────┤
│ [Parameter controls for selected filter]    │
│   Sigma:  [──────●──────]  1.00             │
│   …                                         │
├─────────────────────────────────────────────┤
│ [Add to Pipeline]  [Apply Once]             │
├─────────────────────────────────────────────┤
│ PIPELINE                                    │
│   1. Gaussian Blur  (sigma=1.0)  [✕]        │
│   2. Unsharp Mask   (amount=1.0) [✕]        │
│ [Run Pipeline]  [Clear Pipeline]            │
└─────────────────────────────────────────────┘

The panel emits a Qt signal ``filter_applied(np.ndarray)`` whenever
a filter or pipeline produces a result.  The ViewportGrid connects
this to the active SliceViewerWidget.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    QFrame,
)

from core.events import (
    ProcessingFinishedEvent,
    ProcessingStartedEvent,
    SeriesSelectedEvent,
    event_bus,
)
from core.exceptions import PipelineError
from core.logger import get_logger
from processing.base import FilterParam, FilterRegistry, ImageFilter, ProcessingPipeline

log = get_logger(__name__)


class _ParamWidget(QWidget):
    """
    Auto-generated parameter control for a single FilterParam.

    Provides a unified value() method regardless of the underlying widget type.
    """

    value_changed = Signal()

    def __init__(self, param: FilterParam, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._param = param
        self._ctrl: QWidget
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        if param.type == "bool":
            self._ctrl = QCheckBox()
            self._ctrl.setChecked(bool(param.default))
            self._ctrl.stateChanged.connect(self.value_changed)
            layout.addWidget(self._ctrl)

        elif param.type == "choice":
            self._ctrl = QComboBox()
            for ch in param.choices:
                self._ctrl.addItem(ch)
            self._ctrl.setCurrentText(str(param.default))
            self._ctrl.currentIndexChanged.connect(self.value_changed)
            layout.addWidget(self._ctrl)

        elif param.type == "int":
            self._ctrl = QSpinBox()
            if param.minimum is not None:
                self._ctrl.setMinimum(int(param.minimum))
            if param.maximum is not None:
                self._ctrl.setMaximum(int(param.maximum))
            if param.step is not None:
                self._ctrl.setSingleStep(int(param.step))
            self._ctrl.setValue(int(param.default))
            self._ctrl.valueChanged.connect(self.value_changed)
            layout.addWidget(self._ctrl)

        else:  # float
            self._ctrl = QDoubleSpinBox()
            if param.minimum is not None:
                self._ctrl.setMinimum(float(param.minimum))
            if param.maximum is not None:
                self._ctrl.setMaximum(float(param.maximum))
            if param.step is not None:
                self._ctrl.setSingleStep(float(param.step))
            self._ctrl.setDecimals(3)
            self._ctrl.setValue(float(param.default))
            self._ctrl.valueChanged.connect(self.value_changed)
            layout.addWidget(self._ctrl)

        if param.tooltip:
            self._ctrl.setToolTip(param.tooltip)

    def value(self) -> Any:
        if isinstance(self._ctrl, QCheckBox):
            return self._ctrl.isChecked()
        if isinstance(self._ctrl, QComboBox):
            return self._ctrl.currentText()
        if isinstance(self._ctrl, QSpinBox):
            return self._ctrl.value()
        if isinstance(self._ctrl, QDoubleSpinBox):
            return self._ctrl.value()
        return None

    def reset(self) -> None:
        """Reset the control to the param default."""
        p = self._param
        if isinstance(self._ctrl, QCheckBox):
            self._ctrl.setChecked(bool(p.default))
        elif isinstance(self._ctrl, QComboBox):
            self._ctrl.setCurrentText(str(p.default))
        elif isinstance(self._ctrl, QSpinBox):
            self._ctrl.setValue(int(p.default))
        elif isinstance(self._ctrl, QDoubleSpinBox):
            self._ctrl.setValue(float(p.default))


class ProcessingPanel(QWidget):
    """
    Image processing toolbox panel.

    Signals
    -------
    filter_applied(np.ndarray):
        Emitted when a filter or pipeline produces an output image.
    """

    filter_applied = Signal(object)   # np.ndarray passed as object

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._current_filter: Optional[ImageFilter] = None
        self._param_widgets: dict[str, _ParamWidget] = {}
        self._pipeline = ProcessingPipeline("Session")
        self._current_slice: Optional[np.ndarray] = None

        self._build_ui()
        self._populate_filter_tree()
        self._connect_events()

    # ── UI Construction ──────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QLabel("IMAGE PROCESSING")
        header.setObjectName("PanelHeader")
        root.addWidget(header)

        splitter = QSplitter(Qt.Vertical)
        root.addWidget(splitter)

        # ── Top: Filter tree ─────────────────────────────────────────────────
        tree_box = QGroupBox("Available Filters")
        tbl = QVBoxLayout(tree_box)
        tbl.setContentsMargins(4, 4, 4, 4)
        self._filter_tree = QTreeWidget()
        self._filter_tree.setHeaderHidden(True)
        self._filter_tree.setRootIsDecorated(True)
        self._filter_tree.itemClicked.connect(self._on_filter_selected)
        tbl.addWidget(self._filter_tree)
        splitter.addWidget(tree_box)

        # ── Middle: Parameter controls ────────────────────────────────────────
        param_container = QWidget()
        param_outer = QVBoxLayout(param_container)
        param_outer.setContentsMargins(4, 4, 4, 4)

        self._filter_label = QLabel("Select a filter above")
        self._filter_label.setAlignment(Qt.AlignCenter)
        param_outer.addWidget(self._filter_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self._param_widget_host = QWidget()
        self._param_layout = QFormLayout(self._param_widget_host)
        self._param_layout.setContentsMargins(4, 4, 4, 4)
        scroll.setWidget(self._param_widget_host)
        param_outer.addWidget(scroll, 1)

        # Action buttons
        btn_row = QHBoxLayout()
        self._btn_apply_once = QPushButton("Apply Once")
        self._btn_apply_once.setToolTip("Apply this filter to the current slice (preview)")
        self._btn_apply_once.clicked.connect(self._on_apply_once)
        self._btn_add_pipeline = QPushButton("Add to Pipeline")
        self._btn_add_pipeline.clicked.connect(self._on_add_to_pipeline)
        btn_row.addWidget(self._btn_apply_once)
        btn_row.addWidget(self._btn_add_pipeline)
        param_outer.addLayout(btn_row)

        splitter.addWidget(param_container)

        # ── Bottom: Pipeline ──────────────────────────────────────────────────
        pipeline_box = QGroupBox("Processing Pipeline")
        pl = QVBoxLayout(pipeline_box)
        pl.setContentsMargins(4, 4, 4, 4)

        self._pipeline_list = QListWidget()
        self._pipeline_list.setMaximumHeight(120)
        pl.addWidget(self._pipeline_list)

        run_row = QHBoxLayout()
        self._btn_run = QPushButton("Run Pipeline")
        self._btn_run.setProperty("primary", "true")
        self._btn_run.clicked.connect(self._on_run_pipeline)
        self._btn_clear = QPushButton("Clear")
        self._btn_clear.clicked.connect(self._on_clear_pipeline)
        run_row.addWidget(self._btn_run)
        run_row.addWidget(self._btn_clear)
        pl.addLayout(run_row)

        splitter.addWidget(pipeline_box)
        splitter.setSizes([200, 220, 140])

    def _populate_filter_tree(self) -> None:
        """Fill the filter tree from the FilterRegistry."""
        self._filter_tree.clear()
        by_cat = FilterRegistry.by_category()
        for category in sorted(by_cat.keys()):
            cat_item = QTreeWidgetItem([category])
            cat_item.setFlags(cat_item.flags() & ~Qt.ItemIsSelectable)
            font = cat_item.font(0)
            font.setBold(True)
            cat_item.setFont(0, font)
            for filter_name in by_cat[category]:
                child = QTreeWidgetItem([filter_name])
                child.setData(0, Qt.UserRole, filter_name)
                cat_item.addChild(child)
            self._filter_tree.addTopLevelItem(cat_item)
        self._filter_tree.expandAll()

    # ── Events ────────────────────────────────────────────────────────────────

    def _connect_events(self) -> None:
        event_bus.subscribe(SeriesSelectedEvent, self._on_series_selected)

    def _on_series_selected(self, _event: SeriesSelectedEvent) -> None:
        self._current_slice = None

    # ── Slots ─────────────────────────────────────────────────────────────────

    def set_current_slice(self, image: np.ndarray) -> None:
        """Called by ViewportGrid when the active slice changes."""
        self._current_slice = image.copy()

    def _on_filter_selected(self, item: QTreeWidgetItem, _col: int) -> None:
        filter_name: str | None = item.data(0, Qt.UserRole)
        if not filter_name:
            return
        filter_instance = FilterRegistry.create(filter_name)
        if filter_instance is None:
            return
        self._current_filter = filter_instance
        self._filter_label.setText(f"<b>{filter_name}</b>")
        self._rebuild_param_controls(filter_instance)

    def _rebuild_param_controls(self, filt: ImageFilter) -> None:
        """Remove old parameter widgets and build new ones for *filt*."""
        # Clear old widgets
        while self._param_layout.rowCount():
            self._param_layout.removeRow(0)
        self._param_widgets.clear()

        for param in filt.params:
            pw = _ParamWidget(param)
            self._param_widgets[param.name] = pw
            self._param_layout.addRow(param.label + ":", pw)

        if not filt.params:
            self._param_layout.addRow(QLabel("No parameters"))

    def _collect_params(self) -> dict[str, Any]:
        return {name: pw.value() for name, pw in self._param_widgets.items()}

    def _on_apply_once(self) -> None:
        """Apply the selected filter once to the current slice."""
        if self._current_filter is None:
            log.warning("No filter selected")
            return
        if self._current_slice is None:
            log.warning("No slice loaded — navigate to a slice first")
            return
        params = self._collect_params()
        name = self._current_filter.name
        event_bus.emit(ProcessingStartedEvent(operation_name=name))
        try:
            result = self._current_filter.apply(self._current_slice, **params)
            self.filter_applied.emit(result)
            event_bus.emit(ProcessingFinishedEvent(operation_name=name, success=True))
            log.info("Filter '{}' applied successfully", name)
        except Exception as exc:
            log.exception("Filter '{}' failed", name)
            event_bus.emit(ProcessingFinishedEvent(operation_name=name, success=False, error=str(exc)))

    def _on_add_to_pipeline(self) -> None:
        """Add the selected filter with current params to the pipeline."""
        if self._current_filter is None:
            return
        params = self._collect_params()
        # Create a fresh instance so each step is independent
        fresh = FilterRegistry.create(self._current_filter.name)
        if fresh is None:
            return
        self._pipeline.add_step(fresh, **params)

        # Update list widget display
        param_str = ", ".join(f"{k}={v}" for k, v in params.items()) if params else "—"
        display = f"{len(self._pipeline)} · {fresh.name}  ({param_str})"
        item = QListWidgetItem(display)
        item.setData(Qt.UserRole, len(self._pipeline) - 1)
        self._pipeline_list.addItem(item)
        log.debug("Added '{}' to pipeline (step {})", fresh.name, len(self._pipeline))

    def _on_run_pipeline(self) -> None:
        """Execute the full pipeline on the current slice."""
        if not self._pipeline.steps:
            log.warning("Pipeline is empty")
            return
        if self._current_slice is None:
            log.warning("No slice loaded")
            return
        event_bus.emit(ProcessingStartedEvent(operation_name="Pipeline"))
        try:
            result = self._pipeline.run(self._current_slice)
            self.filter_applied.emit(result)
            event_bus.emit(ProcessingFinishedEvent(operation_name="Pipeline", success=True))
            log.info("Pipeline executed successfully ({} steps)", len(self._pipeline))
        except PipelineError as exc:
            log.exception("Pipeline failed at step {}", exc.step_index)
            event_bus.emit(ProcessingFinishedEvent(
                operation_name="Pipeline", success=False, error=str(exc)
            ))

    def _on_clear_pipeline(self) -> None:
        self._pipeline.clear()
        self._pipeline_list.clear()
        log.debug("Pipeline cleared")
