"""
processing/filters/morphology.py
==================================
Morphological image processing filters.

Filters
-------
* ErosionFilter         — shrink bright regions
* DilationFilter        — expand bright regions
* OpeningFilter         — erosion then dilation (removes small bright spots)
* ClosingFilter         — dilation then erosion (fills small dark holes)
* MorphGradientFilter   — dilation minus erosion (edges)
* TopHatFilter          — original minus opening (bright details on dark bg)
* BlackHatFilter        — closing minus original (dark details on bright bg)
* SkeletonFilter        — morphological skeleton (thinning)
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.morphology import skeletonize

from processing.base import FilterParam, ImageFilter


def _struct_element(shape: str, size: int) -> np.ndarray:
    """Build a structuring element of the requested shape and size."""
    sz = size if size % 2 == 1 else size + 1
    if shape == "circle":
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sz, sz))
    elif shape == "cross":
        return cv2.getStructuringElement(cv2.MORPH_CROSS, (sz, sz))
    else:  # rect
        return cv2.getStructuringElement(cv2.MORPH_RECT, (sz, sz))


_SHAPE_PARAM = FilterParam(
    "shape", "Element shape", "choice", "circle",
    choices=["circle", "rect", "cross"],
    tooltip="Shape of the morphological structuring element",
)
_SIZE_PARAM = FilterParam(
    "size", "Element size (px)", "int", 3,
    minimum=1, maximum=31, step=2,
    tooltip="Diameter of the structuring element",
)
_ITERS_PARAM = FilterParam(
    "iterations", "Iterations", "int", 1,
    minimum=1, maximum=10, step=1,
    tooltip="Number of times the operation is applied",
)


class ErosionFilter(ImageFilter):
    """Erosion — shrinks bright structures; removes thin protrusions."""

    @property
    def name(self) -> str:
        return "Erosion"

    @property
    def category(self) -> str:
        return "Morphology"

    @property
    def params(self) -> list[FilterParam]:
        return [_SIZE_PARAM, _SHAPE_PARAM, _ITERS_PARAM]

    def _apply(
        self, image: np.ndarray,
        size: int = 3, shape: str = "circle", iterations: int = 1,
        **_: Any,
    ) -> np.ndarray:
        kernel = _struct_element(shape, size)
        return cv2.erode(image, kernel, iterations=iterations)


class DilationFilter(ImageFilter):
    """Dilation — expands bright structures; fills tiny holes."""

    @property
    def name(self) -> str:
        return "Dilation"

    @property
    def category(self) -> str:
        return "Morphology"

    @property
    def params(self) -> list[FilterParam]:
        return [_SIZE_PARAM, _SHAPE_PARAM, _ITERS_PARAM]

    def _apply(
        self, image: np.ndarray,
        size: int = 3, shape: str = "circle", iterations: int = 1,
        **_: Any,
    ) -> np.ndarray:
        kernel = _struct_element(shape, size)
        return cv2.dilate(image, kernel, iterations=iterations)


class OpeningFilter(ImageFilter):
    """Opening (erosion → dilation) — removes small bright noise spots."""

    @property
    def name(self) -> str:
        return "Morphological Opening"

    @property
    def category(self) -> str:
        return "Morphology"

    @property
    def params(self) -> list[FilterParam]:
        return [_SIZE_PARAM, _SHAPE_PARAM]

    def _apply(
        self, image: np.ndarray,
        size: int = 3, shape: str = "circle",
        **_: Any,
    ) -> np.ndarray:
        kernel = _struct_element(shape, size)
        return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)


class ClosingFilter(ImageFilter):
    """Closing (dilation → erosion) — fills small dark holes in bright regions."""

    @property
    def name(self) -> str:
        return "Morphological Closing"

    @property
    def category(self) -> str:
        return "Morphology"

    @property
    def params(self) -> list[FilterParam]:
        return [_SIZE_PARAM, _SHAPE_PARAM]

    def _apply(
        self, image: np.ndarray,
        size: int = 3, shape: str = "circle",
        **_: Any,
    ) -> np.ndarray:
        kernel = _struct_element(shape, size)
        return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)


class MorphGradientFilter(ImageFilter):
    """Morphological gradient (dilation − erosion) — thick edges."""

    @property
    def name(self) -> str:
        return "Morphological Gradient"

    @property
    def category(self) -> str:
        return "Morphology"

    @property
    def params(self) -> list[FilterParam]:
        return [_SIZE_PARAM, _SHAPE_PARAM]

    def _apply(
        self, image: np.ndarray,
        size: int = 3, shape: str = "circle",
        **_: Any,
    ) -> np.ndarray:
        kernel = _struct_element(shape, size)
        return cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel)


class TopHatFilter(ImageFilter):
    """Top-hat (image − opening) — highlights bright fine detail."""

    @property
    def name(self) -> str:
        return "Top-Hat Transform"

    @property
    def category(self) -> str:
        return "Morphology"

    @property
    def params(self) -> list[FilterParam]:
        return [_SIZE_PARAM, _SHAPE_PARAM]

    def _apply(
        self, image: np.ndarray,
        size: int = 15, shape: str = "circle",
        **_: Any,
    ) -> np.ndarray:
        kernel = _struct_element(shape, size)
        return cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)


class SkeletonFilter(ImageFilter):
    """
    Morphological skeleton (Zhang-Suen thinning).

    Thresholds the image at the given HU level then skeletonises
    the binary mask.  Returns a float32 binary image (0.0 / 1.0).
    """

    @property
    def name(self) -> str:
        return "Skeletonisation"

    @property
    def category(self) -> str:
        return "Morphology"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("threshold", "Binary threshold (HU)", "float", 0.0,
                        minimum=-2000.0, maximum=3000.0, step=10.0,
                        tooltip="Pixels above this value are set to 1 before skeletonisation"),
        ]

    def _apply(
        self, image: np.ndarray, threshold: float = 0.0, **_: Any
    ) -> np.ndarray:
        binary = (image > threshold).astype(bool)
        skeleton = skeletonize(binary)
        return skeleton.astype(np.float32)
