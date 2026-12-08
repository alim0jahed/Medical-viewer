"""tests/unit/test_core.py — Unit tests for core modules."""

from __future__ import annotations
import threading
import pytest

from core.config import AppSettings, DicomSettings
from core.events import EventBus, SliceChangedEvent, StudyLoadedEvent, WindowLevelChangedEvent
from core.exceptions import (
    DicomFileNotFoundError, DicomMissingTagError, DicomParseError,
    FilterError, InsufficientPointsError, InvalidPlaneError,
    MedicalViewerError, PluginLoadError, VolumeNotLoadedError,
)


class TestAppSettings:
    def test_defaults(self):
        s = AppSettings()
        assert s.app_name == "Medical Viewer"
        assert s.version == "0.1.0"
        assert s.debug is False

    def test_dicom_defaults(self):
        d = DicomSettings()
        assert d.max_workers == 4
        assert d.lazy_load is True

    def test_ensure_directories_creates_paths(self, tmp_path):
        s = AppSettings(data_dir=tmp_path / "data", plugins_dir=tmp_path / "plugins")
        s.logging.log_dir = tmp_path / "logs"
        s.ensure_directories()
        assert (tmp_path / "data").is_dir()
        assert (tmp_path / "plugins").is_dir()
        assert (tmp_path / "logs").is_dir()


class TestEventBus:
    def test_subscribe_and_emit(self):
        bus = EventBus()
        received = []
        bus.subscribe(StudyLoadedEvent, received.append)
        bus.emit(StudyLoadedEvent(study_uid="1.2.3", series_count=3))
        assert len(received) == 1
        assert received[0].study_uid == "1.2.3"

    def test_unsubscribe(self):
        bus = EventBus()
        received = []
        def h(e): received.append(e)
        bus.subscribe(StudyLoadedEvent, h)
        bus.unsubscribe(StudyLoadedEvent, h)
        bus.emit(StudyLoadedEvent(study_uid="x", series_count=0))
        assert received == []

    def test_unsubscribe_unknown_no_crash(self):
        bus = EventBus()
        bus.unsubscribe(StudyLoadedEvent, lambda e: None)

    def test_multiple_handlers_ordered(self):
        bus = EventBus()
        calls = []
        bus.subscribe(SliceChangedEvent, lambda e: calls.append("a"))
        bus.subscribe(SliceChangedEvent, lambda e: calls.append("b"))
        bus.emit(SliceChangedEvent(series_uid="s", plane="axial", index=5))
        assert calls == ["a", "b"]

    def test_handler_exception_does_not_abort_others(self):
        bus = EventBus()
        calls = []
        def bad(e): raise RuntimeError("oops")
        bus.subscribe(StudyLoadedEvent, bad)
        bus.subscribe(StudyLoadedEvent, lambda e: calls.append(1))
        bus.emit(StudyLoadedEvent(study_uid="x", series_count=0))
        assert calls == [1]

    def test_clear(self):
        bus = EventBus()
        calls = []
        bus.subscribe(StudyLoadedEvent, lambda e: calls.append(1))
        bus.clear()
        bus.emit(StudyLoadedEvent(study_uid="x", series_count=0))
        assert calls == []

    def test_wrong_event_type_not_dispatched(self):
        bus = EventBus()
        calls = []
        bus.subscribe(StudyLoadedEvent, lambda e: calls.append(1))
        bus.emit(WindowLevelChangedEvent(window=400, level=40))
        assert calls == []

    def test_thread_safety(self):
        bus = EventBus()
        results = []
        lock = threading.Lock()
        def h(e):
            with lock: results.append(e.series_count)
        bus.subscribe(StudyLoadedEvent, h)
        threads = [threading.Thread(target=bus.emit,
                   args=(StudyLoadedEvent(study_uid=str(i), series_count=i),))
                   for i in range(20)]
        for t in threads: t.start()
        for t in threads: t.join()
        assert len(results) == 20


class TestExceptions:
    def test_all_inherit_from_root(self):
        errors = [
            DicomFileNotFoundError("/p"),
            DicomParseError("/p", "bad"),
            DicomMissingTagError("SOPInstanceUID"),
            VolumeNotLoadedError(),
            InvalidPlaneError("oblique"),
            FilterError("Gaussian"),
            InsufficientPointsError("Distance", 2, 1),
            PluginLoadError("MyPlugin"),
        ]
        for err in errors:
            assert isinstance(err, MedicalViewerError)

    def test_dicom_file_not_found_message(self):
        err = DicomFileNotFoundError("/data/scan.dcm")
        assert "/data/scan.dcm" in str(err)

    def test_invalid_plane_message(self):
        err = InvalidPlaneError("oblique")
        assert "oblique" in str(err)

    def test_insufficient_points_message(self):
        err = InsufficientPointsError("Angle", 3, 2)
        assert "3" in str(err) and "2" in str(err)
