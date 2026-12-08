"""
services/dicom_service.py
=========================
High-level facade for all DICOM-related operations.

This is the single entry point the UI should call.  It orchestrates:
    DicomLoader → DicomSeriesOrganizer → VolumeBuilder

It emits events on the application event bus so the UI can react to
progress, completion, and errors without any direct coupling to this service.

Thread safety
-------------
load_study_async() runs the entire pipeline in a background thread so the
Qt main thread is never blocked.  Results are delivered via event_bus signals
that are connected to Qt slots in the UI layer.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np

from core.events import (
    SeriesSelectedEvent,
    StudyLoadedEvent,
    StudyLoadFailedEvent,
    event_bus,
)
from core.exceptions import MedicalViewerError
from core.logger import get_logger
from dicom.loader import DicomLoader
from dicom.organizer import DicomSeriesOrganizer
from dicom.volume_builder import VolumeBuilder
from models.dicom_models import (
    DicomInstanceMetadata,
    DicomSeriesMetadata,
    DicomStudyMetadata,
)

log = get_logger(__name__)


class DicomService:
    """
    Application-level DICOM service.

    Attributes
    ----------
    current_study : DicomStudyMetadata | None
        The most recently loaded study.
    current_series_uid : str | None
        The currently active (selected) series UID.
    _instance_cache : dict[str, list[DicomInstanceMetadata]]
        Sorted instance metadata per series (avoids re-scanning on series switch).
    _volume_cache : dict[str, np.ndarray]
        Loaded HU volumes keyed by series UID.
    """

    def __init__(
        self,
        loader: Optional[DicomLoader] = None,
        organizer: Optional[DicomSeriesOrganizer] = None,
        builder: Optional[VolumeBuilder] = None,
    ) -> None:
        # Dependency injection with sensible defaults
        self._loader = loader or DicomLoader(max_workers=4, stop_before_pixels=True)
        self._organizer = organizer or DicomSeriesOrganizer()
        self._builder = builder or VolumeBuilder()

        self.current_study: DicomStudyMetadata | None = None
        self.current_series_uid: str | None = None

        self._instance_cache: dict[str, list[DicomInstanceMetadata]] = {}
        self._volume_cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    # ── Public API ────────────────────────────────────────────────────────────

    def load_study_async(self, path: Path) -> threading.Thread:
        """
        Load a DICOM study from *path* in a background thread.

        Events emitted (on the event bus):
            StudyLoadStartedEvent  — immediately after the thread starts
            StudyLoadProgressEvent — periodically during file scanning
            StudyLoadedEvent       — on success
            StudyLoadFailedEvent   — on failure

        Parameters
        ----------
        path:
            Either a directory containing DICOM files or a single .dcm file.

        Returns
        -------
        threading.Thread (already started; caller may join() if needed).
        """
        thread = threading.Thread(
            target=self._load_study_worker,
            args=(path,),
            name="dicom_load",
            daemon=True,
        )
        thread.start()
        return thread

    def load_study(self, path: Path) -> DicomStudyMetadata:
        """
        Synchronous study load.  Blocks until complete.

        Prefer load_study_async() from UI code to keep the interface responsive.
        """
        return self._load_study_worker(path)  # type: ignore[return-value]

    def select_series(self, series_uid: str) -> None:
        """
        Set the active series and emit SeriesSelectedEvent.

        If the volume for *series_uid* is not yet loaded this call is a no-op
        for the volume — the UI should call get_volume() which triggers loading.
        """
        if self.current_study is None:
            log.warning("select_series called but no study is loaded")
            return
        if series_uid not in self.current_study.series:
            log.warning("Series {} not found in current study", series_uid[:20])
            return

        self.current_series_uid = series_uid
        event_bus.emit(SeriesSelectedEvent(series_uid=series_uid))
        log.info("Selected series: {}", series_uid[:20])

    def get_volume(self, series_uid: str) -> np.ndarray:
        """
        Return the 3-D HU volume for *series_uid*.

        Loads and caches the volume on first call.  Thread-safe.

        Parameters
        ----------
        series_uid:
            Series Instance UID.

        Returns
        -------
        np.ndarray of shape (slices, rows, cols), dtype float32.

        Raises
        ------
        KeyError
            If *series_uid* is not in the current study.
        MedicalViewerError
            If volume loading fails.
        """
        with self._lock:
            if series_uid in self._volume_cache:
                return self._volume_cache[series_uid]

        instances = self._instance_cache.get(series_uid)
        if instances is None:
            raise KeyError(f"Series {series_uid!r} has no loaded instances")

        log.info("Building volume for series {} ({} slices)…", series_uid[:20], len(instances))
        volume = self._builder.build_from_metadata(instances)

        with self._lock:
            self._volume_cache[series_uid] = volume

        return volume

    def get_current_volume(self) -> np.ndarray | None:
        """Return the volume for the currently selected series, or None."""
        if self.current_series_uid is None:
            return None
        try:
            return self.get_volume(self.current_series_uid)
        except Exception:
            log.exception("Failed to get current volume")
            return None

    def get_series_metadata(self, series_uid: str) -> DicomSeriesMetadata | None:
        """Return series metadata for *series_uid*, or None."""
        if self.current_study is None:
            return None
        return self.current_study.series.get(series_uid)

    def get_instances(
        self, series_uid: str
    ) -> list[DicomInstanceMetadata]:
        """Return sorted instance metadata list for *series_uid*."""
        return self._instance_cache.get(series_uid, [])

    def clear(self) -> None:
        """Release all cached data and reset service state."""
        with self._lock:
            self._volume_cache.clear()
            self._instance_cache.clear()
            self.current_study = None
            self.current_series_uid = None
        log.info("DicomService cache cleared")

    # ── Background worker ─────────────────────────────────────────────────────

    def _load_study_worker(self, path: Path) -> DicomStudyMetadata | None:
        """
        Executed in background thread by load_study_async().

        Returns DicomStudyMetadata on success, None on failure (error is
        communicated via StudyLoadFailedEvent).
        """
        try:
            log.info("Loading DICOM study from: {}", path)

            if path.is_file():
                datasets = [self._loader.load_file(path)]
            else:
                datasets = self._loader.load_directory(path)

            if not datasets:
                raise MedicalViewerError("No DICOM data found at the given path.")

            # Organise into series and extract metadata
            series_map = self._organizer.organize(datasets)
            study_meta = self._organizer.build_study_metadata(series_map)

            # Cache instance metadata keyed by series UID
            with self._lock:
                self._instance_cache = series_map  # type: ignore[assignment]
                self.current_study = study_meta

            log.info(
                "Study loaded: {} series, {} total instances",
                study_meta.series_count,
                study_meta.total_instances,
            )

            event_bus.emit(
                StudyLoadedEvent(
                    study_uid=study_meta.study_instance_uid,
                    series_count=study_meta.series_count,
                )
            )

            # Auto-select first series
            if study_meta.series:
                first_uid = next(iter(study_meta.series))
                self.select_series(first_uid)

            return study_meta

        except MedicalViewerError as exc:
            log.error("Study load failed: {}", exc)
            event_bus.emit(StudyLoadFailedEvent(path=str(path), error=str(exc)))
            return None
        except Exception:
            log.exception("Unexpected error loading study from '{}'", path)
            event_bus.emit(
                StudyLoadFailedEvent(
                    path=str(path),
                    error="An unexpected error occurred. Check the log for details.",
                )
            )
            return None
