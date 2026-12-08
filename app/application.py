"""
app/application.py — FIXED.

Bugs fixed:
  * register_all_filters() is now called at startup.
"""

from __future__ import annotations
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from core.config import settings
from core.logger import get_logger, setup_logging
from services.dicom_service import DicomService
from ui.main_window import MainWindow

log = get_logger(__name__)


def _load_theme(app: QApplication) -> None:
    qss_path = Path(__file__).parent.parent / "resources" / "themes" / "dark.qss"
    if qss_path.exists():
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))
        log.debug("Dark theme loaded from {}", qss_path)
    else:
        log.warning("Theme file not found: {}", qss_path)


def _register_filters() -> None:
    """Register all built-in image processing filters. FIX: was missing."""
    try:
        from processing.registry import register_all_filters
        count = register_all_filters()
        log.info("Registered {} image processing filters", count)
    except Exception:
        log.exception("Failed to register processing filters")


def create_application() -> tuple[QApplication, MainWindow]:
    setup_logging(
        level=settings.logging.level,
        log_to_file=settings.logging.log_to_file,
        log_dir=settings.logging.log_dir,
        rotation=settings.logging.rotation,
        retention=settings.logging.retention,
    )
    settings.ensure_directories()
    log.info("Starting {} v{}", settings.app_name, settings.version)

    # FIX: register filters BEFORE any UI is constructed
    _register_filters()

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(settings.app_name)
    app.setApplicationVersion(settings.version)
    app.setOrganizationName("MedicalViewer")
    app.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    font = QFont()
    font.setPointSize(settings.ui.font_size)
    app.setFont(font)

    _load_theme(app)

    dicom_service = DicomService()
    window = MainWindow(dicom_service=dicom_service)
    window.show()

    log.info("Application window shown")
    return app, window


def run() -> int:
    app, _window = create_application()
    return app.exec()
