"""
models/dicom_models.py
======================
Pydantic data models representing DICOM study, series, and instance metadata.

Design decisions
----------------
* Pydantic v2 models provide automatic validation and serialisation.
* Kept intentionally flat — no circular references.
* Optional fields mirror the reality that not all DICOM tags are present
  in every file/modality.
* These are value objects: immutable once created, safe to share across threads.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field


# ============================================================================
# Pixel geometry
# ============================================================================

class PixelSpacing(BaseModel):
    """In-plane pixel spacing (mm)."""

    row: float = Field(default=1.0, description="Row spacing in mm (height of a pixel)")
    column: float = Field(default=1.0, description="Column spacing in mm (width of a pixel)")


class ImageOrientation(BaseModel):
    """Image orientation cosines (6 floats: row direction + column direction)."""

    row_cosines: tuple[float, float, float] = Field(default=(1.0, 0.0, 0.0))
    column_cosines: tuple[float, float, float] = Field(default=(0.0, 1.0, 0.0))


class ImagePosition(BaseModel):
    """World position of the top-left pixel of the image (mm)."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


# ============================================================================
# Instance (single DICOM file)
# ============================================================================

class DicomInstanceMetadata(BaseModel):
    """
    Metadata extracted from a single DICOM SOP instance.

    Attributes correspond directly to DICOM tags (snake_case naming).
    """

    # Identity
    sop_instance_uid: str = Field(description="(0008,0018) SOP Instance UID")
    sop_class_uid: str = Field(default="", description="(0008,0016) SOP Class UID")

    # File location (not a DICOM tag — populated by the loader)
    file_path: str = Field(description="Absolute path to the DICOM file on disk")

    # Patient
    patient_name: str = Field(default="Unknown", description="(0010,0010) Patient Name")
    patient_id: str = Field(default="", description="(0010,0020) Patient ID")
    patient_birth_date: Optional[date] = Field(default=None, description="(0010,0030) Birth Date")
    patient_sex: str = Field(default="", description="(0010,0040) Patient Sex")

    # Study
    study_instance_uid: str = Field(default="", description="(0020,000D) Study Instance UID")
    study_date: Optional[date] = Field(default=None, description="(0008,0020) Study Date")
    study_time: Optional[str] = Field(default=None, description="(0008,0030) Study Time")
    study_description: str = Field(default="", description="(0008,1030) Study Description")
    accession_number: str = Field(default="", description="(0008,0050) Accession Number")
    referring_physician: str = Field(default="", description="(0008,0090) Referring Physician")

    # Series
    series_instance_uid: str = Field(default="", description="(0020,000E) Series Instance UID")
    series_number: Optional[int] = Field(default=None, description="(0020,0011) Series Number")
    series_description: str = Field(default="", description="(0008,103E) Series Description")
    modality: str = Field(default="CT", description="(0008,0060) Modality")
    manufacturer: str = Field(default="", description="(0008,0070) Manufacturer")
    body_part: str = Field(default="", description="(0018,0015) Body Part Examined")

    # Image geometry
    instance_number: Optional[int] = Field(default=None, description="(0020,0013) Instance Number")
    rows: int = Field(default=512, description="(0028,0010) Rows")
    columns: int = Field(default=512, description="(0028,0011) Columns")
    pixel_spacing: PixelSpacing = Field(default_factory=PixelSpacing)
    slice_thickness: float = Field(default=1.0, description="(0018,0050) Slice Thickness mm")
    slice_location: Optional[float] = Field(default=None, description="(0020,1041) Slice Location")
    image_position: Optional[ImagePosition] = Field(default=None)
    image_orientation: Optional[ImageOrientation] = Field(default=None)
    number_of_frames: int = Field(default=1, description="(0028,0008) Number of Frames")

    # Windowing
    window_center: float = Field(default=40.0, description="(0028,1050) Window Center HU")
    window_width: float = Field(default=400.0, description="(0028,1051) Window Width HU")

    # Pixel transform
    rescale_intercept: float = Field(default=-1024.0, description="(0028,1052) Rescale Intercept")
    rescale_slope: float = Field(default=1.0, description="(0028,1053) Rescale Slope")
    bits_allocated: int = Field(default=16, description="(0028,0100) Bits Allocated")
    bits_stored: int = Field(default=12, description="(0028,0101) Bits Stored")
    pixel_representation: int = Field(default=0, description="(0028,0103) Pixel Representation")

    model_config = {"frozen": True}  # Immutable value object


# ============================================================================
# Series
# ============================================================================

class DicomSeriesMetadata(BaseModel):
    """
    Aggregated metadata for a complete DICOM series.

    Built by DicomSeriesOrganizer after all instances are loaded.
    """

    series_instance_uid: str
    series_number: Optional[int] = None
    series_description: str = ""
    modality: str = "CT"
    body_part: str = ""
    manufacturer: str = ""

    # Geometry derived from all instances
    slice_count: int = 0
    rows: int = 512
    columns: int = 512
    pixel_spacing: PixelSpacing = Field(default_factory=PixelSpacing)
    slice_thickness: float = 1.0
    slice_spacing: float = 1.0     # Centre-to-centre distance between slices

    # Default window/level (from first instance)
    window_center: float = 40.0
    window_width: float = 400.0

    # Sorted instance UIDs (in anatomical order)
    instance_uids: list[str] = Field(default_factory=list)


# ============================================================================
# Study
# ============================================================================

class DicomStudyMetadata(BaseModel):
    """
    Top-level container for a complete DICOM study.

    A study may contain multiple series (e.g. plain CT + contrast CT).
    """

    study_instance_uid: str
    study_date: Optional[date] = None
    study_description: str = ""
    accession_number: str = ""
    referring_physician: str = ""
    loaded_at: datetime = Field(default_factory=datetime.now)

    # Patient info (same for all series in study)
    patient_name: str = "Unknown"
    patient_id: str = ""
    patient_birth_date: Optional[date] = None
    patient_sex: str = ""

    # Series contained in this study (series_uid → metadata)
    series: dict[str, DicomSeriesMetadata] = Field(default_factory=dict)

    @property
    def series_count(self) -> int:
        """Number of series in this study."""
        return len(self.series)

    @property
    def total_instances(self) -> int:
        """Total number of SOP instances across all series."""
        return sum(s.slice_count for s in self.series.values())
