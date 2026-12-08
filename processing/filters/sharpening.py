"""
processing/filters/sharpening.py
==================================
Image sharpening filters.

Filters
-------
* UnsharpMaskFilter    — classic unsharp masking (Gaussian-subtract)
* LaplacianSharpen     — Laplacian-based edge enhancement
* HighPassFilter       — subtracts a Gaussian low-pass to retain only detail
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from processing.base import FilterParam, ImageFilter


class UnsharpMaskFilter(ImageFilter):
    """
    Unsharp Masking.

    Sharpened = original + amount × (original − blurred)

    Simple and very effective for CT detail enhancement.
    """

    @property
    def name(self) -> str:
        return "Unsharp Mask"

    @property
    def category(self) -> str:
        return "Sharpening"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("sigma", "Blur sigma", "float", 1.0,
                        minimum=0.1, maximum=10.0, step=0.1,
                        tooltip="Gaussian sigma used to create the blurred reference"),
            FilterParam("amount", "Amount", "float", 1.0,
                        minimum=0.0, maximum=5.0, step=0.1,
                        tooltip="Sharpening strength"),
            FilterParam("threshold", "Threshold (HU)", "float", 0.0,
                        minimum=0.0, maximum=100.0, step=1.0,
                        tooltip="Minimum edge strength before sharpening is applied"),
        ]

    def _apply(
        self,
        image: np.ndarray,
        sigma: float = 1.0,
        amount: float = 1.0,
        threshold: float = 0.0,
        **_: Any,
    ) -> np.ndarray:
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
        diff = image - blurred
        if threshold > 0:
            mask = np.abs(diff) >= threshold
            diff = np.where(mask, diff, 0.0)
        return image + amount * diff


class LaplacianSharpenFilter(ImageFilter):
    """
    Laplacian sharpening.

    The Laplacian highlights regions of rapid intensity change.
    Adding a scaled Laplacian back to the original sharpens edges.
    """

    @property
    def name(self) -> str:
        return "Laplacian Sharpening"

    @property
    def category(self) -> str:
        return "Sharpening"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("strength", "Strength", "float", 0.5,
                        minimum=0.0, maximum=3.0, step=0.05,
                        tooltip="How much Laplacian edge response to add back"),
            FilterParam("ksize", "Kernel size", "int", 3,
                        minimum=1, maximum=7, step=2,
                        tooltip="Aperture size for the Laplacian operator"),
        ]

    def _apply(
        self,
        image: np.ndarray,
        strength: float = 0.5,
        ksize: int = 3,
        **_: Any,
    ) -> np.ndarray:
        lap = cv2.Laplacian(image, cv2.CV_32F, ksize=ksize)
        return image - strength * lap   # subtract because Laplacian is sign-inverted


class HighPassFilter(ImageFilter):
    """
    High-pass filter.

    Removes low-frequency content (blur) to leave only edges and fine detail.
    Result = original − Gaussian_blur.

    Useful as a pre-processing step for edge detection or texture analysis.
    """

    @property
    def name(self) -> str:
        return "High-Pass Filter"

    @property
    def category(self) -> str:
        return "Sharpening"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("sigma", "Low-pass sigma", "float", 3.0,
                        minimum=0.5, maximum=20.0, step=0.5,
                        tooltip="Sigma of the Gaussian subtracted from the image"),
            FilterParam("scale", "Output scale", "float", 1.0,
                        minimum=0.1, maximum=10.0, step=0.1,
                        tooltip="Scale the high-frequency residual"),
        ]

    def _apply(
        self,
        image: np.ndarray,
        sigma: float = 3.0,
        scale: float = 1.0,
        **_: Any,
    ) -> np.ndarray:
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
        high_freq = image - blurred
        return high_freq * scale
