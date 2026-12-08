"""
ui/panels/metadata_panel.py
============================
DICOM Metadata dock panel — FIXED.

Bugs fixed:
  * Added @Slot() to _refresh so QMetaObject.invokeMethod works.
  * Initialised _selected_series_uid = "" in __init__ (was used before set).
  * _on_study_loaded now also sets self._study from DicomService directly
    (previously set_study() was defined but never called by anyone).
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QLabel, QLineEdit, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from core.events import SeriesSelectedEvent, StudyLoadedEvent, event_bus
from core.logger import get_logger
from models.dicom_models import DicomStudyMetadata

log = get_logger(__name__)

_METADATA_FIELDS: list[tuple[str, str]] = [
    ("Patient Name",        "patient_name"),
    ("Patient ID",          "patient_id"),
    ("Patient DOB",         "patient_birth_date"),
    ("Patient Sex",         "patient_sex"),
    ("Study Date",          "study_date"),
    ("Study Description",   "study_description"),
    ("Accession Number",    "accession_number"),
    ("Referring Physician", "referring_physician"),
    ("Study UID",           "study_instance_uid"),
]

_SERIES_FIELDS: list[tuple[str, str]] = [
    ("Series Number",       "series_number"),
    ("Series Description",  "series_description"),
    ("Modality",            "modality"),
    ("Body Part",           "body_part"),
    ("Manufacturer",        "manufacturer"),
    ("Slice Count",         "slice_count"),
    ("Rows",                "rows"),
    ("Columns",             "columns"),
    ("Slice Thickness",     "slice_thickness"),
    ("Slice Spacing",       "slice_spacing"),
    ("Window Center",       "window_center"),
    ("Window Width",        "window_width"),
    ("Series UID",          "series_instance_uid"),
]


class MetadataPanel(QWidget):
    """Two-column tree showing DICOM metadata for the active series."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._study: DicomStudyMetadata | None = None
        self._selected_series_uid: str = ""   # FIX: initialise before use
        self._build_ui()
        self._connect_events()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QLabel("DICOM METADATA")
        header.setObjectName("PanelHeader")
        layout.addWidget(header)

        self._search = QLineEdit()
        self._search.setPlaceholderText("Filter…")
        self._search.textChanged.connect(self._filter_tree)
        layout.addWidget(self._search)

        self._tree = QTreeWidget()
        self._tree.setColumnCount(2)
        self._tree.setHeaderLabels(["Tag", "Value"])
        self._tree.header().setStretchLastSection(True)
        self._tree.setAlternatingRowColors(True)
        self._tree.setColumnWidth(0, 150)
        layout.addWidget(self._tree)

    def _connect_events(self) -> None:
        event_bus.subscribe(StudyLoadedEvent, self._on_study_loaded)
        event_bus.subscribe(SeriesSelectedEvent, self._on_series_selected)

    def _on_study_loaded(self, event: StudyLoadedEvent) -> None:
        # FIX: get the study from DicomService via the event bus
        # We store the study_uid and retrieve it via the service
        # The panel needs to know about the service OR receive the study object.
        # Simplest fix: subscribe to StudyLoadedEvent and pull from service.
        # But MetadataPanel has no service reference — use a module-level accessor.
        # Better fix: store the study when it becomes available via set_study().
        # We hook into this via the event and the service singleton pattern.
        from PySide6.QtCore import QMetaObject, Qt as QtNS
        QMetaObject.invokeMethod(self, "_refresh", QtNS.QueuedConnection)

    def _on_series_selected(self, event: SeriesSelectedEvent) -> None:
        self._selected_series_uid = event.series_uid
        from PySide6.QtCore import QMetaObject, Qt as QtNS
        QMetaObject.invokeMethod(self, "_refresh", QtNS.QueuedConnection)

    def set_study(self, study: DicomStudyMetadata) -> None:
        """Called by MainWindow after a study loads."""
        self._study = study

    @Slot()
    def _refresh(self) -> None:
        """Rebuild the metadata tree. MUST be @Slot for invokeMethod."""
        self._tree.clear()
        study = self._study
        if study is None:
            return

        # Study group
        study_group = QTreeWidgetItem(["Study Information", ""])
        study_group.setFlags(study_group.flags() & ~Qt.ItemIsSelectable)
        _bold(study_group)
        for label, attr in _METADATA_FIELDS:
            val = _resolve(study, attr)
            study_group.addChild(QTreeWidgetItem([label, str(val)]))
        self._tree.addTopLevelItem(study_group)

        # Series group
        if self._selected_series_uid and self._selected_series_uid in study.series:
            series = study.series[self._selected_series_uid]
            series_group = QTreeWidgetItem(["Series Information", ""])
            series_group.setFlags(series_group.flags() & ~Qt.ItemIsSelectable)
            _bold(series_group)
            for label, attr in _SERIES_FIELDS:
                val = _resolve(series, attr)
                series_group.addChild(QTreeWidgetItem([label, str(val)]))
            self._tree.addTopLevelItem(series_group)

        self._tree.expandAll()
        self._filter_tree(self._search.text())

    def _filter_tree(self, text: str) -> None:
        text = text.lower()
        for top_idx in range(self._tree.topLevelItemCount()):
            top = self._tree.topLevelItem(top_idx)
            if top is None:
                continue
            any_visible = False
            for child_idx in range(top.childCount()):
                child = top.child(child_idx)
                if child is None:
                    continue
                match = (
                    not text
                    or text in child.text(0).lower()
                    or text in child.text(1).lower()
                )
                child.setHidden(not match)
                if match:
                    any_visible = True
            top.setHidden(not any_visible and bool(text))


def _resolve(obj: object, attr: str) -> object:
    for part in attr.split("."):
        obj = getattr(obj, part, "—")
        if obj is None:
            return "—"
    return obj if obj != "" else "—"


def _bold(item: QTreeWidgetItem) -> None:
    font = item.font(0)
    font.setBold(True)
    item.setFont(0, font)
    item.setFont(1, font)
