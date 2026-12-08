"""tests/unit/test_dicom.py — Unit tests for DICOM loading, organising, and volume building."""

from __future__ import annotations
import numpy as np
import pytest
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from dicom.organizer import DicomSeriesOrganizer, extract_instance_metadata
from dicom.volume_builder import VolumeBuilder
from core.exceptions import DicomMissingTagError, VolumeAssemblyError
from models.dicom_models import PixelSpacing


def _make_dataset(sop_uid="1.2.3", series_uid="s1", study_uid="st1",
                  instance_number=1, z_position=0.0, rows=16, cols=16,
                  window_center=40.0, window_width=400.0,
                  slope=1.0, intercept=-1024.0, pixel_value=1024) -> Dataset:
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPInstanceUID = sop_uid
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    ds.SeriesInstanceUID = series_uid
    ds.StudyInstanceUID = study_uid
    ds.PatientName = "Test^Patient"
    ds.PatientID = "TEST001"
    ds.StudyDate = "20240101"
    ds.StudyDescription = "Synthetic CT"
    ds.SeriesDescription = "Test Series"
    ds.Modality = "CT"
    ds.InstanceNumber = instance_number
    ds.Rows = rows
    ds.Columns = cols
    ds.PixelSpacing = [0.5, 0.5]
    ds.SliceThickness = 1.0
    ds.ImagePositionPatient = [0.0, 0.0, z_position]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.WindowCenter = window_center
    ds.WindowWidth = window_width
    ds.RescaleSlope = slope
    ds.RescaleIntercept = intercept
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.PixelRepresentation = 0
    ds.NumberOfFrames = 1
    ds.filename = f"/fake/{sop_uid}.dcm"
    pixels = np.full((rows, cols), pixel_value, dtype=np.uint16)
    ds._pixel_array = pixels
    return ds


class TestExtractInstanceMetadata:
    def test_basic_extraction(self):
        ds = _make_dataset(sop_uid="1.1.1", series_uid="2.2.2", z_position=5.0)
        meta = extract_instance_metadata(ds)
        assert meta.sop_instance_uid == "1.1.1"
        assert meta.series_instance_uid == "2.2.2"
        assert meta.patient_name == "Test^Patient"
        assert meta.modality == "CT"

    def test_pixel_spacing_extracted(self):
        ds = _make_dataset()
        meta = extract_instance_metadata(ds)
        assert meta.pixel_spacing == PixelSpacing(row=0.5, column=0.5)

    def test_image_position_extracted(self):
        ds = _make_dataset(z_position=10.5)
        meta = extract_instance_metadata(ds)
        assert meta.image_position is not None
        assert meta.image_position.z == pytest.approx(10.5)

    def test_window_level_extracted(self):
        ds = _make_dataset(window_center=50.0, window_width=300.0)
        meta = extract_instance_metadata(ds)
        assert meta.window_center == pytest.approx(50.0)
        assert meta.window_width == pytest.approx(300.0)

    def test_missing_sop_uid_raises(self):
        ds = Dataset()
        with pytest.raises(DicomMissingTagError):
            extract_instance_metadata(ds)

    def test_study_date_parsed(self):
        ds = _make_dataset()
        meta = extract_instance_metadata(ds)
        assert meta.study_date is not None
        assert meta.study_date.year == 2024


class TestDicomSeriesOrganizer:
    def _make_series(self, n, series_uid="s1"):
        return [_make_dataset(sop_uid=f"sop.{i}", series_uid=series_uid,
                              instance_number=i, z_position=float(i))
                for i in range(n)]

    def test_single_series_grouped(self):
        org = DicomSeriesOrganizer()
        result = org.organize(self._make_series(5))
        assert len(result) == 1 and len(result["s1"]) == 5

    def test_two_series_separated(self):
        org = DicomSeriesOrganizer()
        result = org.organize(self._make_series(3, "s1") + self._make_series(4, "s2"))
        assert len(result["s1"]) == 3 and len(result["s2"]) == 4

    def test_slices_sorted_by_z(self):
        datasets = [_make_dataset(sop_uid=f"sop.{i}", series_uid="s1",
                                  instance_number=i, z_position=float(10-i))
                    for i in range(5)]
        org = DicomSeriesOrganizer()
        result = org.organize(datasets)
        zs = [m.image_position.z for m in result["s1"]]
        assert zs == sorted(zs)

    def test_build_study_metadata(self):
        org = DicomSeriesOrganizer()
        result = org.organize(self._make_series(10))
        study = org.build_study_metadata(result)
        assert study.patient_name == "Test^Patient"
        assert study.series_count == 1
        assert study.total_instances == 10

    def test_bad_dataset_skipped(self):
        good = self._make_series(3)
        bad = Dataset()   # no SOPInstanceUID
        org = DicomSeriesOrganizer()
        result = org.organize(good + [bad])
        assert sum(len(v) for v in result.values()) == 3

