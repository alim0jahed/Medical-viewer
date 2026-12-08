"""
processing/filters/thresholding.py
====================================
Thresholding filters — convert grayscale to binary or multi-label masks.

Filters
-------
* BinaryThresholdFilter    — simple HU cutoff
* OtsuThresholdFilter      — automatic bimodal optimal threshold
* AdaptiveThresholdFilter  — local neighbourhood thresholding
* MultiLevelThreshold      — N-level Otsu (skimage)
* NormalisationFilter      — rescale intensities to a fixed HU range
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.filters import threshold_multiotsu

from processing.base import FilterParam, ImageFilter


class BinaryThresholdFilter(ImageFilter):
    """
    Simple binary threshold at a user-specified HU value.

    Pixels above the threshold become 1.0; others become 0.0.
    """

    @property
    def name(self) -> str:
        return "Binary Threshold"

    @property
    def category(self) -> str:
        return "Thresholding"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("threshold", "Threshold (HU)", "float", 0.0,
                        minimum=-2000.0, maximum=3000.0, step=10.0),
            FilterParam("invert", "Invert", "bool", False,
                        tooltip="Invert the binary result"),
        ]

    def _apply(
        self,
        image: np.ndarray,
        threshold: float = 0.0,
        invert: bool = False,
        **_: Any,
    ) -> np.ndarray:
        result = (image > threshold).astype(np.float32)
        return 1.0 - result if invert else result


class OtsuThresholdFilter(ImageFilter):
    """
    Otsu's method — automatically finds the optimal threshold to separate
    two classes (foreground / background) by minimising intra-class variance.
    Returns a binary float32 image.
    """

    @property
    def name(self) -> str:
        return "Otsu Threshold"

    @property
    def category(self) -> str:
        return "Thresholding"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("invert", "Invert", "bool", False),
        ]

    def _apply(
        self, image: np.ndarray, invert: bool = False, **_: Any
    ) -> np.ndarray:
        # Normalise to uint8 for cv2.threshold
        vmin, vmax = float(image.min()), float(image.max())
        if vmax == vmin:
            return np.zeros_like(image)
        norm = ((image - vmin) / (vmax - vmin) * 255).astype(np.uint8)
        _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        result = binary.astype(np.float32) / 255.0
        return 1.0 - result if invert else result


class AdaptiveThresholdFilter(ImageFilter):
    """
    Adaptive (local) threshold — each pixel is compared to the mean or
    Gaussian-weighted mean of its neighbourhood.

    Useful for images with uneven illumination.
    """

    @property
    def name(self) -> str:
        return "Adaptive Threshold"

    @property
    def category(self) -> str:
        return "Thresholding"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("block_size", "Block size (px)", "int", 11,
                        minimum=3, maximum=101, step=2,
                        tooltip="Size of the neighbourhood for local threshold"),
            FilterParam("C", "Constant C", "float", 2.0,
                        minimum=-50.0, maximum=50.0, step=0.5,
                        tooltip="Constant subtracted from the local mean"),
            FilterParam("method", "Method", "choice", "gaussian",
                        choices=["mean", "gaussian"]),
        ]

    def _apply(
        self,
        image: np.ndarray,
        block_size: int = 11,
        C: float = 2.0,
        method: str = "gaussian",
        **_: Any,
    ) -> np.ndarray:
        vmin, vmax = float(image.min()), float(image.max())
        if vmax == vmin:
            return np.zeros_like(image)
        norm = ((image - vmin) / (vmax - vmin) * 255).astype(np.uint8)
        bs = block_size if block_size % 2 == 1 else block_size + 1
        cv_method = (
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C
            if method == "gaussian"
            else cv2.ADAPTIVE_THRESH_MEAN_C
        )
        result = cv2.adaptiveThreshold(
            norm, 255, cv_method, cv2.THRESH_BINARY, bs, int(C)
        )
        return result.astype(np.float32) / 255.0


class MultiLevelThresholdFilter(ImageFilter):
    """
    Multi-level Otsu thresholding.

    Divides the image into N classes using multiple optimal thresholds.
    Returns a label image where each pixel value is its class index (0…N-1).
    """

    @property
    def name(self) -> str:
        return "Multi-Level Threshold"

    @property
    def category(self) -> str:
        return "Thresholding"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("classes", "Number of classes", "int", 3,
                        minimum=2, maximum=8, step=1,
                        tooltip="How many intensity classes to separate"),
        ]

    def _apply(
        self, image: np.ndarray, classes: int = 3, **_: Any
    ) -> np.ndarray:
        thresholds = threshold_multiotsu(image, classes=classes)
        labels = np.digitize(image, thresholds).astype(np.float32)
        # Normalise labels to [0, 1] so the viewer can display them
        return labels / float(classes - 1)


class NormalisationFilter(ImageFilter):
    """
    Intensity normalisation — linearly rescale image intensities to a
    target HU range [out_min, out_max].

    Useful before applying algorithms that expect a specific input range.
    """

    @property
    def name(self) -> str:
        return "Normalisation"

    @property
    def category(self) -> str:
        return "Thresholding"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("out_min", "Output min (HU)", "float", 0.0,
                        minimum=-4096.0, maximum=4096.0, step=10.0),
            FilterParam("out_max", "Output max (HU)", "float", 1000.0,
                        minimum=-4096.0, maximum=4096.0, step=10.0),
        ]

    def _apply(
        self,
        image: np.ndarray,
        out_min: float = 0.0,
        out_max: float = 1000.0,
        **_: Any,
    ) -> np.ndarray:
        vmin, vmax = float(image.min()), float(image.max())
        if vmax == vmin:
            return np.full_like(image, out_min)
        scaled = (image - vmin) / (vmax - vmin)
        return scaled * (out_max - out_min) + out_min
