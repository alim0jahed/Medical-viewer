"""
dicom/organizer.py
==================
Groups raw pydicom datasets into studies and series and sorts slices.

Design decisions
----------------
* Sorting uses ImagePositionPatient (0020,0032) Z-coordinate, which is the
  most reliable method for CT.  Falls back to SliceLocation, then
  InstanceNumber if the preferred tag is absent.
* All metadata extraction is centralised here; downstream code works with
  the typed DicomInstanceMetadata / DicomSeriesMetadata / DicomStudyMetadata
  models rather than raw pydicom attributes.
* The organizer is stateless and therefore thread-safe.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Sequence

import numpy as np
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence as DicomSequence

from core.exceptions import DicomMissingTagError
from core.interfaces import ISeriesOrganizer
from core.logger import get_logger
from models.dicom_models import (
    DicomInstanceMetadata,
    DicomSeriesMetadata,
    DicomStudyMetadata,
    ImageOrientation,
    ImagePosition,
    PixelSpacing,
)

log = get_logger(__name__)


# ============================================================================
# Metadata extraction helpers
# ============================================================================

def _get_str(ds: Dataset, tag: str, default: str = "") -> str:
    """Safely read a string DICOM attribute."""
    val = getattr(ds, tag, None)
    if val is None:
        return default
    return str(val).strip()


def _get_float(ds: Dataset, tag: str, default: float = 0.0) -> float:
    """Safely read a numeric DICOM attribute as float."""
    val = getattr(ds, tag, None)
    if val is None:
        return default
    try:
        # Some tags are multi-valued (e.g. WindowCenter)
        if hasattr(val, "__iter__") and not isinstance(val, str):
            return float(list(val)[0])
        return float(val)
    except (TypeError, ValueError):
        return default


def _get_int(ds: Dataset, tag: str, default: int = 0) -> int:
    """Safely read an integer DICOM attribute."""
    try:
        return int(_get_float(ds, tag, float(default)))
    except (TypeError, ValueError):
        return default


def _parse_dicom_date(date_str: str) -> date | None:
    """Parse DICOM date string 'YYYYMMDD' into a Python date object."""
    if not date_str or len(date_str) < 8:
        return None
    try:
        return date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
    except ValueError:
        return None


def _extract_pixel_spacing(ds: Dataset) -> PixelSpacing:
    """Extract in-plane pixel spacing (row, column) in mm."""
    val = getattr(ds, "PixelSpacing", None)
    if val is not None and len(val) >= 2:
        return PixelSpacing(row=float(val[0]), column=float(val[1]))
    # Imager Pixel Spacing is a fallback used in projection radiography
    val2 = getattr(ds, "ImagerPixelSpacing", None)
    if val2 is not None and len(val2) >= 2:
        return PixelSpacing(row=float(val2[0]), column=float(val2[1]))
    return PixelSpacing()


def _extract_image_position(ds: Dataset) -> ImagePosition | None:
    """Extract ImagePositionPatient as ImagePosition."""
    val = getattr(ds, "ImagePositionPatient", None)
    if val is not None and len(val) == 3:
        return ImagePosition(x=float(val[0]), y=float(val[1]), z=float(val[2]))
    return None


def _extract_image_orientation(ds: Dataset) -> ImageOrientation | None:
    """Extract ImageOrientationPatient as ImageOrientation."""
    val = getattr(ds, "ImageOrientationPatient", None)
    if val is not None and len(val) == 6:
        return ImageOrientation(
            row_cosines=(float(val[0]), float(val[1]), float(val[2])),
            column_cosines=(float(val[3]), float(val[4]), float(val[5])),
        )
    return None


def extract_instance_metadata(ds: Dataset) -> DicomInstanceMetadata:
    """
    Extract DicomInstanceMetadata from a single pydicom Dataset.

    Parameters
    ----------
    ds:
        A pydicom Dataset (does not need pixel data loaded).

    Returns
    -------
    DicomInstanceMetadata (frozen value object).

    Raises
    ------
    DicomMissingTagError
        If SOPInstanceUID is absent (minimum required tag).
    """
    sop_uid = _get_str(ds, "SOPInstanceUID")
    if not sop_uid:
        raise DicomMissingTagError("SOPInstanceUID")

    file_path = getattr(ds, "filename", "") or ""

    return DicomInstanceMetadata(
        # Identity
        sop_instance_uid=sop_uid,
        sop_class_uid=_get_str(ds, "SOPClassUID"),
        file_path=str(file_path),

        # Patient
        patient_name=_get_str(ds, "PatientName", "Unknown"),
        patient_id=_get_str(ds, "PatientID"),
        patient_birth_date=_parse_dicom_date(_get_str(ds, "PatientBirthDate")),
        patient_sex=_get_str(ds, "PatientSex"),

        # Study
        study_instance_uid=_get_str(ds, "StudyInstanceUID"),
        study_date=_parse_dicom_date(_get_str(ds, "StudyDate")),
        study_time=_get_str(ds, "StudyTime") or None,
        study_description=_get_str(ds, "StudyDescription"),
        accession_number=_get_str(ds, "AccessionNumber"),
        referring_physician=_get_str(ds, "ReferringPhysicianName"),

        # Series
        series_instance_uid=_get_str(ds, "SeriesInstanceUID"),
        series_number=_get_int(ds, "SeriesNumber") or None,
        series_description=_get_str(ds, "SeriesDescription"),
        modality=_get_str(ds, "Modality", "CT"),
        manufacturer=_get_str(ds, "Manufacturer"),
        body_part=_get_str(ds, "BodyPartExamined"),

        # Image geometry
        instance_number=_get_int(ds, "InstanceNumber") or None,
        rows=_get_int(ds, "Rows", 512),
        columns=_get_int(ds, "Columns", 512),
        pixel_spacing=_extract_pixel_spacing(ds),
        slice_thickness=_get_float(ds, "SliceThickness", 1.0),
        slice_location=_get_float(ds, "SliceLocation") or None,
        image_position=_extract_image_position(ds),
        image_orientation=_extract_image_orientation(ds),
        number_of_frames=_get_int(ds, "NumberOfFrames", 1),

        # Windowing
        window_center=_get_float(ds, "WindowCenter", 40.0),
        window_width=_get_float(ds, "WindowWidth", 400.0),

        # Pixel transform
        rescale_intercept=_get_float(ds, "RescaleIntercept", -1024.0),
        rescale_slope=_get_float(ds, "RescaleSlope", 1.0),
        bits_allocated=_get_int(ds, "BitsAllocated", 16),
        bits_stored=_get_int(ds, "BitsStored", 12),
        pixel_representation=_get_int(ds, "PixelRepresentation", 0),
    )


# ============================================================================
# Series organizer
# ============================================================================

class DicomSeriesOrganizer(ISeriesOrganizer):
    """
    Groups pydicom datasets by SeriesInstanceUID and sorts slices within each series.

    Sorting priority (highest to lowest reliability):
        1. ImagePositionPatient Z coordinate (most reliable for CT)
        2. SliceLocation
        3. InstanceNumber
        4. File name (last resort)
    """

    def organize(
        self, datasets: Sequence[Dataset]
    ) -> dict[str, list[DicomInstanceMetadata]]:
        """
        Organise *datasets* into a mapping of series_uid → sorted metadata list.

        Parameters
        ----------
        datasets:
            Unsorted list of pydicom datasets from one or more series.

        Returns
        -------
        dict[str, list[DicomInstanceMetadata]]
            Keys are SeriesInstanceUID strings; values are metadata lists
            sorted in anatomical order (inferior → superior for CT).
        """
        # ── Step 1: extract metadata ─────────────────────────────────────────
        raw_map: dict[str, list[DicomInstanceMetadata]] = {}
        skipped = 0

        for ds in datasets:
            try:
                meta = extract_instance_metadata(ds)
            except Exception:
                log.warning("Skipping dataset with missing SOPInstanceUID")
                skipped += 1
                continue

            raw_map.setdefault(meta.series_instance_uid, []).append(meta)

        if skipped:
            log.warning("Skipped {} datasets during metadata extraction", skipped)

        # ── Step 2: sort each series ─────────────────────────────────────────
        sorted_map: dict[str, list[DicomInstanceMetadata]] = {}
        for series_uid, instances in raw_map.items():
            sorted_map[series_uid] = self._sort_instances(instances)
            log.debug(
                "Series {} — {} instances sorted", series_uid[:20], len(instances)
            )

        log.info(
            "Organised {} datasets into {} series ({} skipped)",
            len(datasets) - skipped,
            len(sorted_map),
            skipped,
        )
        return sorted_map

    def build_study_metadata(
        self,
        series_map: dict[str, list[DicomInstanceMetadata]],
    ) -> DicomStudyMetadata:
        """
        Build a DicomStudyMetadata from the organised series map.

        Parameters
        ----------
        series_map:
            Output of :meth:`organize`.

        Returns
        -------
        DicomStudyMetadata with all series embedded.
        """
        if not series_map:
            raise ValueError("series_map is empty — nothing to build study from")

        # Use first instance of first series for study-level fields
        first_series = next(iter(series_map.values()))
        first = first_series[0]

        series_meta: dict[str, DicomSeriesMetadata] = {}
        for series_uid, instances in series_map.items():
            series_meta[series_uid] = self._build_series_metadata(series_uid, instances)

        return DicomStudyMetadata(
            study_instance_uid=first.study_instance_uid,
            study_date=first.study_date,
            study_description=first.study_description,
            accession_number=first.accession_number,
            referring_physician=first.referring_physician,
            patient_name=first.patient_name,
            patient_id=first.patient_id,
            patient_birth_date=first.patient_birth_date,
            patient_sex=first.patient_sex,
            series=series_meta,
        )

    # ── Private helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _sort_instances(
        instances: list[DicomInstanceMetadata],
    ) -> list[DicomInstanceMetadata]:
        """Return *instances* sorted in anatomical order."""

        def sort_key(m: DicomInstanceMetadata) -> tuple[float, float, int, str]:
            # Primary: Z position from ImagePositionPatient
            z = m.image_position.z if m.image_position else float("nan")
            # Secondary: SliceLocation
            sl = m.slice_location if m.slice_location is not None else float("nan")
            # Tertiary: InstanceNumber
            inst = m.instance_number if m.instance_number is not None else 9_999_999
            # Quaternary: filename
            fname = m.file_path

            # Prefer valid floats over NaN
            if not np.isnan(z):
                return (0, z, inst, fname)
            if not np.isnan(sl):
                return (1, sl, inst, fname)
            return (2, 0.0, inst, fname)

        return sorted(instances, key=sort_key)

    @staticmethod
    def _build_series_metadata(
        series_uid: str,
        instances: list[DicomInstanceMetadata],
    ) -> DicomSeriesMetadata:
        """Derive DicomSeriesMetadata from a sorted list of instances."""
        first = instances[0]

        # Compute slice spacing from first two slices (if position available)
        slice_spacing = first.slice_thickness
        if (
            len(instances) >= 2
            and instances[0].image_position
            and instances[1].image_position
        ):
            dz = abs(
                instances[1].image_position.z - instances[0].image_position.z
            )
            if dz > 0:
                slice_spacing = dz

        return DicomSeriesMetadata(
            series_instance_uid=series_uid,
            series_number=first.series_number,
            series_description=first.series_description,
            modality=first.modality,
            body_part=first.body_part,
            manufacturer=first.manufacturer,
            slice_count=len(instances),
            rows=first.rows,
            columns=first.columns,
            pixel_spacing=first.pixel_spacing,
            slice_thickness=first.slice_thickness,
            slice_spacing=slice_spacing,
            window_center=first.window_center,
            window_width=first.window_width,
            instance_uids=[m.sop_instance_uid for m in instances],
        )
