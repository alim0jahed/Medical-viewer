"""
core/interfaces.py
==================
Abstract base classes (interfaces) for every major subsystem.

Design decisions
----------------
* Programming to interfaces, not implementations (Dependency Inversion).
* All concrete classes in dicom/, rendering/, processing/, etc. implement
  one or more of these ABCs.
* No concrete imports here — zero circular-dependency risk.
* Python's abc.ABC + abstractmethod enforce the contract at instantiation time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Generator, Sequence

import numpy as np


# ============================================================================
# DICOM / IO interfaces
# ============================================================================

class IDicomLoader(ABC):
    """Contract for loading DICOM files from disk."""

    @abstractmethod
    def load_file(self, path: Path) -> Any:
        """Load a single DICOM file and return a dataset object."""

    @abstractmethod
    def load_directory(self, directory: Path) -> list[Any]:
        """Recursively load all DICOM files from *directory*."""

    @abstractmethod
    def load_directory_streamed(
        self, directory: Path
    ) -> Generator[Any, None, None]:
        """Yield DICOM datasets one at a time for memory-efficient loading."""


class ISeriesOrganizer(ABC):
    """Contract for grouping raw DICOM datasets into series."""

    @abstractmethod
    def organize(self, datasets: Sequence[Any]) -> dict[str, list[Any]]:
        """
        Group *datasets* by Series Instance UID.

        Returns
        -------
        dict mapping series_uid → sorted list of datasets.
        """


class IVolumeBuilder(ABC):
    """Contract for assembling a 3-D NumPy volume from a sorted DICOM series."""

    @abstractmethod
    def build(self, datasets: Sequence[Any]) -> np.ndarray:
        """
        Build a 3-D array with shape (slices, rows, cols) in Hounsfield Units.

        Parameters
        ----------
        datasets:
            Sorted DICOM datasets belonging to a single series.

        Returns
        -------
        np.ndarray with dtype float32.
        """


# ============================================================================
# Rendering interfaces
# ============================================================================

class ISliceRenderer(ABC):
    """Contract for 2-D slice rendering (MPR views)."""

    @abstractmethod
    def render_slice(
        self,
        volume: np.ndarray,
        index: int,
        plane: str,
        window: float,
        level: float,
    ) -> np.ndarray:
        """
        Render a single 2-D slice as an 8-bit RGB array.

        Parameters
        ----------
        volume:
            3-D float32 HU volume (slices, rows, cols).
        index:
            Slice index along the requested *plane*.
        plane:
            One of ``"axial"``, ``"coronal"``, ``"sagittal"``.
        window:
            Window width (HU range).
        level:
            Window centre (HU midpoint).

        Returns
        -------
        np.ndarray with shape (H, W, 3) and dtype uint8.
        """


class IVolumeRenderer(ABC):
    """Contract for interactive 3-D volume rendering."""

    @abstractmethod
    def set_volume(self, volume: np.ndarray, spacing: tuple[float, float, float]) -> None:
        """Upload the volume to the rendering pipeline."""

    @abstractmethod
    def set_transfer_function(
        self,
        opacity_points: list[tuple[float, float]],
        color_points: list[tuple[float, float, float, float, float]],
    ) -> None:
        """Configure opacity and colour transfer functions."""

    @abstractmethod
    def render(self) -> None:
        """Trigger a render update."""


# ============================================================================
# Image processing interfaces
# ============================================================================

class IImageFilter(ABC):
    """
    Contract for a single image processing step.

    All filters operate on 2-D float32 NumPy arrays and return a new array
    of the same shape. They must be stateless and thread-safe.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable filter name shown in the UI."""

    @property
    @abstractmethod
    def category(self) -> str:
        """Category string for grouping in the toolbox (e.g. 'Noise Reduction')."""

    @abstractmethod
    def apply(self, image: np.ndarray, **params: Any) -> np.ndarray:
        """
        Apply the filter to *image*.

        Parameters
        ----------
        image:
            2-D float32 array (single slice or projection).
        **params:
            Filter-specific keyword arguments (kernel size, sigma, …).

        Returns
        -------
        Filtered float32 array with the same shape as *image*.
        """


class IProcessingPipeline(ABC):
    """Contract for a composable chain of IImageFilter steps."""

    @abstractmethod
    def add_step(self, filter_: IImageFilter, **params: Any) -> None:
        """Append a filter step with its parameters."""

    @abstractmethod
    def remove_step(self, index: int) -> None:
        """Remove the step at position *index*."""

    @abstractmethod
    def run(self, image: np.ndarray) -> np.ndarray:
        """Execute all steps in order and return the result."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all steps."""


# ============================================================================
# Segmentation interfaces
# ============================================================================

class ISegmentationAlgorithm(ABC):
    """Contract for segmentation algorithms."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Algorithm display name."""

    @abstractmethod
    def segment(self, volume: np.ndarray, **params: Any) -> np.ndarray:
        """
        Produce a label map from *volume*.

        Returns
        -------
        np.ndarray with the same spatial shape as *volume*, dtype uint8,
        where 0 = background and N = label N.
        """


# ============================================================================
# Measurement interfaces
# ============================================================================

class IMeasurementTool(ABC):
    """Contract for interactive measurement tools."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tool display name (e.g. 'Distance', 'Angle')."""

    @property
    @abstractmethod
    def icon_name(self) -> str:
        """Resource icon key."""

    @abstractmethod
    def compute(self, *points: tuple[float, float, float]) -> dict[str, Any]:
        """
        Compute the measurement from world-space *points*.

        Returns
        -------
        dict containing at least ``{"value": float, "unit": str}``.
        """


# ============================================================================
# Plugin interfaces
# ============================================================================

class IPlugin(ABC):
    """
    Base contract for all Medical Viewer plugins.

    Plugins are discovered at runtime from the user's plugins directory.
    They must not import from the application core at module load time to
    avoid circular imports — use lazy imports inside method bodies instead.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique plugin identifier (no spaces)."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable plugin name."""

    @property
    @abstractmethod
    def version(self) -> str:
        """Semantic version string (e.g. '1.0.0')."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Short description shown in the plugin manager."""

    @abstractmethod
    def activate(self) -> None:
        """Called once when the plugin is loaded."""

    @abstractmethod
    def deactivate(self) -> None:
        """Called when the plugin is disabled or the application exits."""


class IFilterPlugin(IPlugin):
    """Plugin that contributes one or more IImageFilter implementations."""

    @abstractmethod
    def get_filters(self) -> list[IImageFilter]:
        """Return the list of filters provided by this plugin."""


class ISegmentationPlugin(IPlugin):
    """Plugin that contributes segmentation algorithms."""

    @abstractmethod
    def get_algorithms(self) -> list[ISegmentationAlgorithm]:
        """Return the list of segmentation algorithms provided by this plugin."""


# ============================================================================
# Export interfaces
# ============================================================================

class IExporter(ABC):
    """Contract for export backends (PNG, DICOM, STL, …)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Exporter name."""

    @property
    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """File extensions this exporter handles (e.g. ['.png', '.jpg'])."""

    @abstractmethod
    def export(self, data: Any, output_path: Path, **options: Any) -> None:
        """Write *data* to *output_path*."""
