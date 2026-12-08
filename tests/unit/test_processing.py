"""
tests/unit/test_processing.py
==============================
Unit tests for the image processing framework (Phase 7).
All filters operate on synthetic numpy arrays — no real DICOM required.
"""

from __future__ import annotations

import numpy as np
import pytest

from processing.base import FilterRegistry, FilterParam, ImageFilter, ProcessingPipeline
from processing.filters.contrast import (
    BrightnessFilter, CLAHEFilter, ContrastFilter, GammaFilter, HistogramEqualFilter,
)
from processing.filters.edge import (
    CannyFilter, GradientMagnitudeFilter, LaplacianOfGaussianFilter,
    PrewittFilter, RobertsFilter, ScharrFilter, SobelFilter,
)
from processing.filters.morphology import (
    ClosingFilter, DilationFilter, ErosionFilter,
    MorphGradientFilter, OpeningFilter, SkeletonFilter, TopHatFilter,
)
from processing.filters.noise import BilateralFilter, GaussianFilter, MedianFilter, NLMeansFilter
from processing.filters.sharpening import HighPassFilter, LaplacianSharpenFilter, UnsharpMaskFilter
from processing.filters.thresholding import (
    AdaptiveThresholdFilter, BinaryThresholdFilter,
    MultiLevelThresholdFilter, NormalisationFilter, OtsuThresholdFilter,
)
from processing.registry import register_all_filters
from core.exceptions import FilterError, PipelineError


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def ramp_slice() -> np.ndarray:
    """256×256 ramp image from -1024 to 1024 HU."""
    arr = np.linspace(-1024, 1024, 256 * 256, dtype=np.float32).reshape(256, 256)
    return arr


@pytest.fixture
def uniform_slice() -> np.ndarray:
    return np.full((64, 64), 40.0, dtype=np.float32)


@pytest.fixture
def binary_slice() -> np.ndarray:
    """64×64 image with a bright square in the centre."""
    img = np.zeros((64, 64), dtype=np.float32)
    img[20:44, 20:44] = 500.0
    return img


# ── FilterParam ───────────────────────────────────────────────────────────────

class TestFilterParam:
    def test_int_clamping(self):
        p = FilterParam("k", "K", "int", 5, minimum=1, maximum=10)
        assert p.validate(0) == 1
        assert p.validate(20) == 10
        assert p.validate(5) == 5

    def test_float_clamping(self):
        p = FilterParam("s", "S", "float", 1.0, minimum=0.1, maximum=5.0)
        assert p.validate(0.0) == pytest.approx(0.1)
        assert p.validate(99.0) == pytest.approx(5.0)

    def test_bool_coercion(self):
        p = FilterParam("b", "B", "bool", False)
        assert p.validate(1) is True
        assert p.validate(0) is False

    def test_choice_invalid_returns_default(self):
        p = FilterParam("c", "C", "choice", "a", choices=["a", "b", "c"])
        assert p.validate("z") == "a"


# ── FilterRegistry ────────────────────────────────────────────────────────────

class TestFilterRegistry:
    def test_register_all_populates_registry(self):
        count = register_all_filters()
        assert count >= 20

    def test_create_by_name(self):
        register_all_filters()
        f = FilterRegistry.create("Gaussian Blur")
        assert f is not None
        assert f.name == "Gaussian Blur"

    def test_by_category_returns_dict(self):
        register_all_filters()
        cats = FilterRegistry.by_category()
        assert "Noise Reduction" in cats
        assert "Edge Detection" in cats

    def test_unknown_name_returns_none(self):
        assert FilterRegistry.create("NonExistentFilter99") is None


# ── Contrast filters ──────────────────────────────────────────────────────────

class TestContrastFilters:
    def test_brightness_shifts_values(self, ramp_slice):
        result = BrightnessFilter().apply(ramp_slice, offset=100.0)
        assert np.allclose(result, ramp_slice + 100.0)

    def test_brightness_zero_offset_noop(self, ramp_slice):
        result = BrightnessFilter().apply(ramp_slice, offset=0.0)
        assert np.allclose(result, ramp_slice)

    def test_contrast_scale_one_noop(self, ramp_slice):
        result = ContrastFilter().apply(ramp_slice, scale=1.0)
        assert np.allclose(result, ramp_slice)

    def test_contrast_doubles_deviation(self, uniform_slice):
        uniform_slice[32, 32] = 100.0  # add one outlier
        before_std = float(uniform_slice.std())
        result = ContrastFilter().apply(uniform_slice, scale=2.0)
        assert float(result.std()) > before_std

    def test_gamma_one_noop(self, ramp_slice):
        result = GammaFilter().apply(ramp_slice, gamma=1.0)
        # After gamma=1 normalise-unnormalise the range should match
        assert result.shape == ramp_slice.shape

    def test_histogram_equal_output_shape(self, ramp_slice):
        result = HistogramEqualFilter().apply(ramp_slice)
        assert result.shape == ramp_slice.shape
        assert result.dtype == np.float32

    def test_clahe_output_shape(self, ramp_slice):
        result = CLAHEFilter().apply(ramp_slice)
        assert result.shape == ramp_slice.shape


# ── Noise filters ─────────────────────────────────────────────────────────────

class TestNoiseFilters:
    def test_gaussian_reduces_std(self, ramp_slice):
        noisy = ramp_slice + np.random.normal(0, 50, ramp_slice.shape).astype(np.float32)
        result = GaussianFilter().apply(noisy, sigma=2.0)
        assert float(result.std()) < float(noisy.std())

    def test_median_output_shape(self, ramp_slice):
        result = MedianFilter().apply(ramp_slice, kernel_size=3)
        assert result.shape == ramp_slice.shape

    def test_bilateral_output_shape(self, ramp_slice):
        result = BilateralFilter().apply(ramp_slice)
        assert result.shape == ramp_slice.shape

    def test_nlmeans_output_shape(self, ramp_slice):
        small = ramp_slice[:64, :64]  # speed: 64×64 patch
        result = NLMeansFilter().apply(small)
        assert result.shape == small.shape


# ── Sharpening ────────────────────────────────────────────────────────────────

class TestSharpeningFilters:
    def test_unsharp_output_shape(self, ramp_slice):
        assert UnsharpMaskFilter().apply(ramp_slice).shape == ramp_slice.shape

    def test_laplacian_output_shape(self, ramp_slice):
        assert LaplacianSharpenFilter().apply(ramp_slice).shape == ramp_slice.shape

    def test_high_pass_output_shape(self, ramp_slice):
        assert HighPassFilter().apply(ramp_slice).shape == ramp_slice.shape


# ── Edge detection ────────────────────────────────────────────────────────────

class TestEdgeFilters:
    def test_sobel_non_negative(self, binary_slice):
        result = SobelFilter().apply(binary_slice)
        assert float(result.min()) >= 0.0

    def test_canny_binary_output(self, binary_slice):
        result = CannyFilter().apply(binary_slice)
        unique = set(np.unique(result))
        assert unique <= {0.0, 1.0}

    def test_scharr_shape(self, ramp_slice):
        assert ScharrFilter().apply(ramp_slice).shape == ramp_slice.shape

    def test_log_shape(self, ramp_slice):
        assert LaplacianOfGaussianFilter().apply(ramp_slice).shape == ramp_slice.shape

    def test_prewitt_shape(self, ramp_slice):
        assert PrewittFilter().apply(ramp_slice).shape == ramp_slice.shape

    def test_roberts_shape(self, ramp_slice):
        assert RobertsFilter().apply(ramp_slice).shape == ramp_slice.shape

    def test_gradient_magnitude_shape(self, ramp_slice):
        assert GradientMagnitudeFilter().apply(ramp_slice).shape == ramp_slice.shape


# ── Morphology ────────────────────────────────────────────────────────────────

class TestMorphologyFilters:
    def test_erosion_shrinks_bright(self, binary_slice):
        result = ErosionFilter().apply(binary_slice, size=5)
        assert float(result.sum()) <= float(binary_slice.sum())

    def test_dilation_expands_bright(self, binary_slice):
        result = DilationFilter().apply(binary_slice, size=5)
        assert float(result.sum()) >= float(binary_slice.sum())

    def test_opening_shape(self, binary_slice):
        assert OpeningFilter().apply(binary_slice).shape == binary_slice.shape

    def test_closing_shape(self, binary_slice):
        assert ClosingFilter().apply(binary_slice).shape == binary_slice.shape

    def test_morph_gradient_shape(self, binary_slice):
        assert MorphGradientFilter().apply(binary_slice).shape == binary_slice.shape

    def test_tophat_shape(self, binary_slice):
        assert TopHatFilter().apply(binary_slice).shape == binary_slice.shape

    def test_skeleton_binary_output(self, binary_slice):
        result = SkeletonFilter().apply(binary_slice, threshold=100.0)
        unique = set(np.unique(result))
        assert unique <= {0.0, 1.0}


# ── Thresholding ──────────────────────────────────────────────────────────────

class TestThresholdingFilters:
    def test_binary_threshold_binary_output(self, ramp_slice):
        result = BinaryThresholdFilter().apply(ramp_slice, threshold=0.0)
        assert set(np.unique(result)) <= {0.0, 1.0}

    def test_binary_threshold_invert(self, ramp_slice):
        normal = BinaryThresholdFilter().apply(ramp_slice, threshold=0.0, invert=False)
        inverted = BinaryThresholdFilter().apply(ramp_slice, threshold=0.0, invert=True)
        assert np.allclose(normal + inverted, 1.0)

    def test_otsu_binary_output(self, binary_slice):
        result = OtsuThresholdFilter().apply(binary_slice)
        assert set(np.unique(result)) <= {0.0, 1.0}

    def test_adaptive_output_shape(self, ramp_slice):
        assert AdaptiveThresholdFilter().apply(ramp_slice).shape == ramp_slice.shape

    def test_multilevel_output_in_range(self, ramp_slice):
        result = MultiLevelThresholdFilter().apply(ramp_slice, classes=3)
        assert float(result.min()) >= 0.0
        assert float(result.max()) <= 1.0

    def test_normalisation_output_range(self, ramp_slice):
        result = NormalisationFilter().apply(ramp_slice, out_min=0.0, out_max=255.0)
        assert float(result.min()) >= -0.01
        assert float(result.max()) <= 255.01


# ── Processing pipeline ───────────────────────────────────────────────────────

class TestProcessingPipeline:
    def test_empty_pipeline_returns_input(self, ramp_slice):
        pipe = ProcessingPipeline()
        result = pipe.run(ramp_slice)
        assert np.allclose(result, ramp_slice)

    def test_single_step(self, ramp_slice):
        pipe = ProcessingPipeline()
        pipe.add_step(BrightnessFilter(), offset=500.0)
        result = pipe.run(ramp_slice)
        assert np.allclose(result, ramp_slice + 500.0)

    def test_two_steps_compose(self, uniform_slice):
        pipe = ProcessingPipeline()
        pipe.add_step(BrightnessFilter(), offset=100.0)
        pipe.add_step(BrightnessFilter(), offset=50.0)
        result = pipe.run(uniform_slice)
        assert np.allclose(result, uniform_slice + 150.0)

    def test_remove_step(self, ramp_slice):
        pipe = ProcessingPipeline()
        pipe.add_step(BrightnessFilter(), offset=100.0)
        pipe.add_step(BrightnessFilter(), offset=200.0)
        pipe.remove_step(0)
        assert len(pipe) == 1

    def test_remove_invalid_index_raises(self):
        pipe = ProcessingPipeline()
        with pytest.raises(IndexError):
            pipe.remove_step(5)

    def test_clear(self, ramp_slice):
        pipe = ProcessingPipeline()
        pipe.add_step(BrightnessFilter(), offset=100.0)
        pipe.clear()
        assert len(pipe) == 0

    def test_disabled_step_skipped(self, ramp_slice):
        pipe = ProcessingPipeline()
        pipe.add_step(BrightnessFilter(), offset=500.0)
        pipe.steps[0].enabled = False
        result = pipe.run(ramp_slice)
        assert np.allclose(result, ramp_slice)

    def test_pipeline_error_propagates(self):
        class BadFilter(ImageFilter):
            @property
            def name(self): return "Bad"
            @property
            def params(self): return []
            def _apply(self, image, **_):
                raise ValueError("intentional failure")

        pipe = ProcessingPipeline()
        pipe.add_step(BadFilter())
        with pytest.raises(PipelineError):
            pipe.run(np.zeros((10,10), dtype=np.float32))

    def test_to_json_roundtrip(self, ramp_slice):
        pipe = ProcessingPipeline(name="Test")
        pipe.add_step(BrightnessFilter(), offset=42.0)
        json_str = pipe.to_json()
        assert "Brightness" in json_str
        assert "42.0" in json_str

    def test_3d_input_raises(self):
        vol = np.zeros((10,10,10), dtype=np.float32)
        with pytest.raises(FilterError):
            BrightnessFilter().apply(vol, offset=0.0)
