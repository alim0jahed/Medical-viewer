"""
core/exceptions.py
==================
Application-wide exception hierarchy.

All custom exceptions inherit from MedicalViewerError so callers can
catch the entire family with a single ``except MedicalViewerError``.
"""

from __future__ import annotations


# ============================================================================
# Root
# ============================================================================

class MedicalViewerError(Exception):
    """Base class for all application exceptions."""


# ============================================================================
# DICOM
# ============================================================================

class DicomError(MedicalViewerError):
    """Base class for DICOM-related errors."""


class DicomFileNotFoundError(DicomError):
    """Raised when a requested DICOM file does not exist on disk."""

    def __init__(self, path: str) -> None:
        super().__init__(f"DICOM file not found: {path}")
        self.path = path


class DicomParseError(DicomError):
    """Raised when a file cannot be parsed as valid DICOM."""

    def __init__(self, path: str, reason: str = "") -> None:
        msg = f"Failed to parse DICOM file: {path}"
        if reason:
            msg += f" — {reason}"
        super().__init__(msg)
        self.path = path
        self.reason = reason


class DicomMissingTagError(DicomError):
    """Raised when a required DICOM tag is absent from a dataset."""

    def __init__(self, tag: str, path: str = "") -> None:
        msg = f"Required DICOM tag '{tag}' is missing"
        if path:
            msg += f" in file: {path}"
        super().__init__(msg)
        self.tag = tag
        self.path = path


class VolumeAssemblyError(DicomError):
    """Raised when slices cannot be assembled into a coherent 3-D volume."""


# ============================================================================
# Rendering
# ============================================================================

class RenderingError(MedicalViewerError):
    """Base class for rendering errors."""


class VolumeNotLoadedError(RenderingError):
    """Raised when a render operation is requested before a volume is loaded."""

    def __init__(self) -> None:
        super().__init__("No volume is currently loaded. Load a DICOM series first.")


class InvalidPlaneError(RenderingError):
    """Raised when an unrecognised MPR plane identifier is used."""

    def __init__(self, plane: str) -> None:
        super().__init__(
            f"Unknown MPR plane '{plane}'. Expected 'axial', 'coronal', or 'sagittal'."
        )
        self.plane = plane


# ============================================================================
# Processing
# ============================================================================

class ProcessingError(MedicalViewerError):
    """Base class for image processing errors."""


class FilterError(ProcessingError):
    """Raised when an image filter fails to apply."""

    def __init__(self, filter_name: str, reason: str = "") -> None:
        msg = f"Filter '{filter_name}' failed"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)
        self.filter_name = filter_name


class PipelineError(ProcessingError):
    """Raised when a processing pipeline step fails."""

    def __init__(self, step_index: int, filter_name: str, reason: str = "") -> None:
        msg = f"Pipeline step {step_index} ('{filter_name}') failed"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)
        self.step_index = step_index
        self.filter_name = filter_name


# ============================================================================
# Segmentation
# ============================================================================

class SegmentationError(MedicalViewerError):
    """Base class for segmentation errors."""


class InvalidLabelError(SegmentationError):
    """Raised when an out-of-range label index is used."""

    def __init__(self, label_id: int, max_labels: int) -> None:
        super().__init__(
            f"Label {label_id} is out of range (max {max_labels})."
        )
        self.label_id = label_id
        self.max_labels = max_labels


# ============================================================================
# Measurements
# ============================================================================

class MeasurementError(MedicalViewerError):
    """Base class for measurement errors."""


class InsufficientPointsError(MeasurementError):
    """Raised when a measurement tool receives fewer points than required."""

    def __init__(self, tool_name: str, required: int, provided: int) -> None:
        super().__init__(
            f"'{tool_name}' requires {required} point(s) but received {provided}."
        )
        self.tool_name = tool_name
        self.required = required
        self.provided = provided


# ============================================================================
# Plugin
# ============================================================================

class PluginError(MedicalViewerError):
    """Base class for plugin system errors."""


class PluginLoadError(PluginError):
    """Raised when a plugin module cannot be imported."""

    def __init__(self, plugin_name: str, reason: str = "") -> None:
        msg = f"Failed to load plugin '{plugin_name}'"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)
        self.plugin_name = plugin_name


class PluginConflictError(PluginError):
    """Raised when two plugins register the same identifier."""

    def __init__(self, plugin_name: str) -> None:
        super().__init__(
            f"Plugin '{plugin_name}' is already registered. Use a unique name."
        )
        self.plugin_name = plugin_name


# ============================================================================
# Export
# ============================================================================

class ExportError(MedicalViewerError):
    """Base class for export errors."""


class UnsupportedFormatError(ExportError):
    """Raised when an export format is not supported by any registered exporter."""

    def __init__(self, extension: str) -> None:
        super().__init__(
            f"No exporter is registered for file extension '{extension}'."
        )
        self.extension = extension
