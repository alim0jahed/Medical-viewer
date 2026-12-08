"""
ui/panels/study_browser_panel.py
=================================
Study Browser dock panel — FIXED.

Bugs fixed:
  * Added @Slot() to _refresh_tree so QMetaObject.invokeMethod works.
  * Added @Slot() decorator import.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QLabel, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from core.events import StudyLoadedEvent, event_bus
from core.logger import get_logger
from services.dicom_service import DicomService

log = get_logger(__name__)

_COLUMNS = ["Series", "Modality", "Slices", "Description"]


class StudyBrowserPanel(QWidget):
    def __init__(self, dicom_service: DicomService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._service = dicom_service
        self._build_ui()
        self._connect_events()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QLabel("STUDY BROWSER")
        header.setObjectName("PanelHeader")
        layout.addWidget(header)

        self._tree = QTreeWidget()
        self._tree.setObjectName("StudyTree")
        self._tree.setColumnCount(len(_COLUMNS))
        self._tree.setHeaderLabels(_COLUMNS)
        self._tree.setAlternatingRowColors(True)
        self._tree.setRootIsDecorated(True)
        self._tree.header().setStretchLastSection(True)
        self._tree.setColumnWidth(0, 60)
        self._tree.setColumnWidth(1, 60)
        self._tree.setColumnWidth(2, 50)
        self._tree.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self._tree)

    def _connect_events(self) -> None:
        event_bus.subscribe(StudyLoadedEvent, self._on_study_loaded)

    def _on_study_loaded(self, event: StudyLoadedEvent) -> None:
        # Must schedule on GUI thread - requires @Slot on target method
        from PySide6.QtCore import QMetaObject, Qt as QtNS
        QMetaObject.invokeMethod(self, "_refresh_tree", QtNS.QueuedConnection)

    @Slot()
    def _refresh_tree(self) -> None:
        """Populate the tree from the current study. MUST be @Slot for invokeMethod."""
        self._tree.clear()
        study = self._service.current_study
        if study is None:
            return

        study_label = (
            f"{study.patient_name} — "
            f"{study.study_description or 'Study'} "
            f"({study.study_date or 'No date'})"
        )
        study_item = QTreeWidgetItem([study_label, "", "", ""])
        study_item.setFlags(study_item.flags() & ~Qt.ItemIsSelectable)
        font = study_item.font(0)
        font.setBold(True)
        study_item.setFont(0, font)
        self._tree.addTopLevelItem(study_item)

        for series_uid, series in study.series.items():
            series_label = f"#{series.series_number or '?'}"
            item = QTreeWidgetItem([
                series_label,
                series.modality,
                str(series.slice_count),
                series.series_description or "—",
            ])
            item.setData(0, Qt.UserRole, series_uid)
            study_item.addChild(item)

        self._tree.expandAll()
        log.debug("Study browser refreshed: {} series", study.series_count)

    def _on_item_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        series_uid: str | None = item.data(0, Qt.UserRole)
        if series_uid:
            self._service.select_series(series_uid)
            log.debug("Series selected from browser: {}", series_uid[:20])
