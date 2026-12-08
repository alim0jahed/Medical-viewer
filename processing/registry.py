"""
processing/registry.py
=======================
Auto-registers all built-in filters with the FilterRegistry.

Import this module once at application startup (done in app/application.py)
to make every filter available by name.

Design: explicit registration list — avoids fragile glob/importlib magic
while still keeping registration completely separate from filter code.
"""

from __future__ import annotations

from processing.base import FilterRegistry
from processing.filters.contrast import (
    BrightnessFilter,
    CLAHEFilter,
    ContrastFilter,
    GammaFilter,
    HistogramEqualFilter,
)
from processing.filters.edge import (
    CannyFilter,
    GradientMagnitudeFilter,
    LaplacianOfGaussianFilter,
    PrewittFilter,
    RobertsFilter,
    ScharrFilter,
    SobelFilter,
)
from processing.filters.morphology import (
    ClosingFilter,
    DilationFilter,
    ErosionFilter,
    MorphGradientFilter,
    OpeningFilter,
    SkeletonFilter,
    TopHatFilter,
)
from processing.filters.noise import (
    BilateralFilter,
    GaussianFilter,
    MedianFilter,
    NLMeansFilter,
)
from processing.filters.sharpening import (
    HighPassFilter,
    LaplacianSharpenFilter,
    UnsharpMaskFilter,
)
from processing.filters.thresholding import (
    AdaptiveThresholdFilter,
    BinaryThresholdFilter,
    MultiLevelThresholdFilter,
    NormalisationFilter,
    OtsuThresholdFilter,
)
from core.logger import get_logger

log = get_logger(__name__)

_ALL_FILTERS = [
    # Contrast
    BrightnessFilter,
    ContrastFilter,
    GammaFilter,
    HistogramEqualFilter,
    CLAHEFilter,
    # Noise Reduction
    GaussianFilter,
    MedianFilter,
    BilateralFilter,
    NLMeansFilter,
    # Sharpening
    UnsharpMaskFilter,
    LaplacianSharpenFilter,
    HighPassFilter,
    # Edge Detection
    SobelFilter,
    ScharrFilter,
    CannyFilter,
    LaplacianOfGaussianFilter,
    PrewittFilter,
    RobertsFilter,
    GradientMagnitudeFilter,
    # Morphology
    ErosionFilter,
    DilationFilter,
    OpeningFilter,
    ClosingFilter,
    MorphGradientFilter,
    TopHatFilter,
    SkeletonFilter,
    # Thresholding
    BinaryThresholdFilter,
    OtsuThresholdFilter,
    AdaptiveThresholdFilter,
    MultiLevelThresholdFilter,
    NormalisationFilter,
]


def register_all_filters() -> int:
    """
    Register every built-in filter with FilterRegistry.

    Returns
    -------
    int
        Number of filters successfully registered.
    """
    count = 0
    for klass in _ALL_FILTERS:
        try:
            FilterRegistry.register_class(klass)
            count += 1
        except Exception:
            log.exception("Failed to register filter class: {}", klass.__name__)

    log.info("Registered {} built-in image filters across {} categories",
             count, len(FilterRegistry.by_category()))
    return count
