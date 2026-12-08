"""
dicom/loader.py
===============
Concrete DICOM file loader implementing IDicomLoader.

Responsibilities
----------------
* Load single DICOM files using pydicom.
* Scan directories recursively for DICOM files.
* Support streamed (generator-based) loading for large studies.
* Emit progress events via the event bus.
* Report errors via structured exceptions — never silently skip bad files
  without logging.

Thread safety
-------------
PyDicom's dcmread is not thread-safe when reading pixel data with
force=True.  Each worker creates its own dataset; the loader itself has no
shared mutable state and is therefore safe to instantiate in multiple threads.
"""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
from typing import Generator, Sequence

import pydicom
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError

from core.events import (
    StudyLoadFailedEvent,
    StudyLoadProgressEvent,
    StudyLoadStartedEvent,
    event_bus,
)
from core.exceptions import DicomFileNotFoundError, DicomParseError
from core.interfaces import IDicomLoader
from core.logger import get_logger

log = get_logger(__name__)

# File extensions that are definitely NOT DICOM and can be skipped fast
_SKIP_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif",
    ".pdf", ".txt", ".xml", ".json", ".csv",
    ".zip", ".tar", ".gz", ".7z",
    ".exe", ".dll", ".py", ".pyc",
    ".db", ".sqlite",
}


class DicomLoader(IDicomLoader):
    """
    Loads DICOM datasets from the filesystem using pydicom.

    Parameters
    ----------
    max_workers:
        Number of threads used by load_directory().
        Set to 1 to disable parallelism (useful in tests).
    stop_before_pixels:
        When True pixel data is not decoded during directory scans.
        Pixel data is fetched lazily when the slice is actually rendered.
    """

    def __init__(
        self,
        max_workers: int = 4,
        stop_before_pixels: bool = True,
    ) -> None:
        self._max_workers = max_workers
        self._stop_before_pixels = stop_before_pixels

    # ── IDicomLoader interface ────────────────────────────────────────────────

    def load_file(self, path: Path) -> Dataset:
        """
        Load a single DICOM file.

        Parameters
        ----------
        path:
            Absolute or relative path to the DICOM file.

        Returns
        -------
        pydicom.Dataset

        Raises
        ------
        DicomFileNotFoundError
            If the file does not exist on disk.
        DicomParseError
            If the file exists but is not valid DICOM.
        """
        if not path.exists():
            raise DicomFileNotFoundError(str(path))

        try:
            dataset = pydicom.dcmread(
                str(path),
                stop_before_pixels=False,  # Full load for single-file requests
                force=False,
            )
            log.debug("Loaded DICOM file: {}", path.name)
            return dataset
        except InvalidDicomError as exc:
            raise DicomParseError(str(path), str(exc)) from exc
        except Exception as exc:
            raise DicomParseError(str(path), str(exc)) from exc

    def load_directory(self, directory: Path) -> list[Dataset]:
        """
        Recursively load all DICOM files from *directory* using a thread pool.

        Parameters
        ----------
        directory:
            Root directory to scan.

        Returns
        -------
        List of pydicom.Dataset objects (unordered).
        """
        if not directory.is_dir():
            raise DicomFileNotFoundError(str(directory))

        paths = self._collect_dicom_paths(directory)
        total = len(paths)
        log.info("Found {} candidate DICOM files in '{}'", total, directory)
        event_bus.emit(StudyLoadStartedEvent(path=str(directory), estimated_files=total))

        datasets: list[Dataset] = []
        failed = 0

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="dicom_loader",
        ) as executor:
            futures = {
                executor.submit(self._safe_read, p): p for p in paths
            }
            for done_idx, future in enumerate(
                concurrent.futures.as_completed(futures), start=1
            ):
                result = future.result()
                if result is not None:
                    datasets.append(result)
                else:
                    failed += 1

                if done_idx % 50 == 0 or done_idx == total:
                    event_bus.emit(
                        StudyLoadProgressEvent(
                            path=str(directory),
                            loaded=done_idx,
                            total=total,
                        )
                    )

        log.info(
            "Loaded {}/{} DICOM files ({} failed) from '{}'",
            len(datasets), total, failed, directory,
        )

        if not datasets:
            event_bus.emit(
                StudyLoadFailedEvent(
                    path=str(directory),
                    error="No valid DICOM files found in directory.",
                )
            )

        return datasets

    def load_directory_streamed(
        self, directory: Path
    ) -> Generator[Dataset, None, None]:
        """
        Yield DICOM datasets one at a time without accumulating them all in RAM.

        Useful for very large studies when the caller wants to process or
        organise datasets on the fly.
        """
        if not directory.is_dir():
            raise DicomFileNotFoundError(str(directory))

        paths = self._collect_dicom_paths(directory)
        total = len(paths)
        log.info("Streaming {} DICOM files from '{}'", total, directory)

        for idx, path in enumerate(paths, start=1):
            dataset = self._safe_read(path)
            if dataset is not None:
                yield dataset
            if idx % 100 == 0:
                log.debug("Streamed {}/{} files", idx, total)

    # ── Private helpers ──────────────────────────────────────────────────────

    def _collect_dicom_paths(self, directory: Path) -> list[Path]:
        """
        Walk *directory* recursively and collect candidate DICOM paths.

        Files with known non-DICOM extensions are skipped immediately.
        Everything else is included — DICOM files often have no extension
        or use non-standard extensions like `.dcm`, `.ima`, `.img`.
        """
        candidates: list[Path] = []
        for path in directory.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() in _SKIP_EXTENSIONS:
                continue
            candidates.append(path)
        return candidates

    def _safe_read(self, path: Path) -> Dataset | None:
        """
        Attempt to read one DICOM file; return None on failure (never raise).

        This is the callable submitted to the thread pool so that one bad
        file does not abort the entire load.
        """
        try:
            return pydicom.dcmread(
                str(path),
                stop_before_pixels=self._stop_before_pixels,
                force=False,
            )
        except InvalidDicomError:
            log.debug("Skipping non-DICOM file: {}", path.name)
            return None
        except Exception:
            log.warning("Unexpected error reading '{}' — skipping", path)
            return None
