"""
ui/panels/measurements_panel.py — FIXED.

Bugs fixed:
  * Added @Slot() to _refresh_list.
"""

from __future__ import annotations
from pathlib import Path

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QButtonGroup, QFileDialog, QGroupBox, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QPushButton,
    QRadioButton, QVBoxLayout, QWidget,
)

from core.events import MeasurementAddedEvent, MeasurementRemovedEvent, SeriesSelectedEvent, event_bus
from core.logger import get_logger
from measurements.manager import MeasurementManager
from measurements.tools import ALL_MEASUREMENT_TOOLS

log = get_logger(__name__)


class MeasurementsPanel(QWidget):
    tool_selected = Signal(str)

    def __init__(self, measurement_manager: MeasurementManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._manager = measurement_manager
        self._build_ui()
        self._connect_events()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QLabel("MEASUREMENTS")
        header.setObjectName("PanelHeader")
        root.addWidget(header)

        tool_box = QGroupBox("Active Tool")
        tl = QVBoxLayout(tool_box)
        tl.setContentsMargins(6, 6, 6, 6)
        self._tool_group = QButtonGroup(self)
        self._tool_radios: dict[str, QRadioButton] = {}

        for tool in ALL_MEASUREMENT_TOOLS:
            rb = QRadioButton(tool.name)
            self._tool_group.addButton(rb)
            self._tool_radios[tool.name] = rb
            tl.addWidget(rb)
            rb.clicked.connect(lambda checked, name=tool.name: self._on_tool_clicked(name))

        if self._tool_radios:
            list(self._tool_radios.values())[0].setChecked(True)
        root.addWidget(tool_box)

        list_box = QGroupBox("Recorded Measurements")
        ll = QVBoxLayout(list_box)
        ll.setContentsMargins(4, 4, 4, 4)
        self._list = QListWidget()
        self._list.setAlternatingRowColors(True)
        ll.addWidget(self._list)

        btn_row = QHBoxLayout()
        self._btn_remove = QPushButton("Remove")
        self._btn_remove.clicked.connect(self._on_remove)
        self._btn_clear = QPushButton("Clear All")
        self._btn_clear.clicked.connect(self._on_clear)
        self._btn_export = QPushButton("Export JSON")
        self._btn_export.clicked.connect(self._on_export)
        btn_row.addWidget(self._btn_remove)
        btn_row.addWidget(self._btn_clear)
        btn_row.addWidget(self._btn_export)
        ll.addLayout(btn_row)
        root.addWidget(list_box)
        root.addStretch()

    def _connect_events(self) -> None:
        event_bus.subscribe(MeasurementAddedEvent, self._on_measurement_added)
        event_bus.subscribe(MeasurementRemovedEvent, self._on_measurement_removed)
        event_bus.subscribe(SeriesSelectedEvent, self._on_series_changed)

    def _on_measurement_added(self, event: MeasurementAddedEvent) -> None:
        from PySide6.QtCore import QMetaObject, Qt as QtNS
        QMetaObject.invokeMethod(self, "_refresh_list", QtNS.QueuedConnection)

    def _on_measurement_removed(self, event: MeasurementRemovedEvent) -> None:
        from PySide6.QtCore import QMetaObject, Qt as QtNS
        QMetaObject.invokeMethod(self, "_refresh_list", QtNS.QueuedConnection)

    def _on_series_changed(self, _event: SeriesSelectedEvent) -> None:
        self._manager.clear()

    def _on_tool_clicked(self, name: str) -> None:
        self.tool_selected.emit(name)

    @Slot()
    def _refresh_list(self) -> None:
        """Refresh measurement list. MUST be @Slot for invokeMethod."""
        self._list.clear()
        for result in self._manager.all():
            item = QListWidgetItem(result.summary())
            item.setData(Qt.UserRole, result.measurement_id)
            self._list.addItem(item)

    def _on_remove(self) -> None:
        item = self._list.currentItem()
        if item:
            self._manager.remove(item.data(Qt.UserRole))

    def _on_clear(self) -> None:
        self._manager.clear()
        self._refresh_list()

    def _on_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Measurements", "measurements.json", "JSON Files (*.json)")
        if path:
            self._manager.save_json(Path(path))
