"""
processing/filters/edge.py
============================
Edge detection filters.

Filters
-------
* SobelFilter           — gradient magnitude using Sobel kernels
* ScharrFilter          — higher-accuracy alternative to Sobel
* CannyFilter           — optimal Canny edge detector
* LaplacianOfGaussian   — LoG (Marr-Hildreth) edge detector
* PrewittFilter         — simple first-order gradient
* RobertsFilter         — cross-gradient (very fast, thin edges)
* GradientMagnitude     — first-order gradient magnitude (generic)
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy import ndimage as ndi

from processing.base import FilterParam, ImageFilter


def _normalize_to_float32(image: np.ndarray) -> np.ndarray:
    """Normalise image to [0, 1] float32 for edge operators."""
    vmin, vmax = float(image.min()), float(image.max())
    if vmax == vmin:
        return np.zeros_like(image, dtype=np.float32)
    return ((image - vmin) / (vmax - vmin)).astype(np.float32)


class SobelFilter(ImageFilter):
    """Sobel edge detector — gradient magnitude in X and Y directions."""

    @property
    def name(self) -> str:
        return "Sobel Edge"

    @property
    def category(self) -> str:
        return "Edge Detection"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("ksize", "Kernel size", "int", 3,
                        minimum=1, maximum=7, step=2,
                        tooltip="Sobel kernel aperture (1, 3, 5, or 7)"),
            FilterParam("direction", "Direction", "choice", "magnitude",
                        choices=["magnitude", "x", "y"],
                        tooltip="Compute X, Y, or combined magnitude"),
        ]

    def _apply(
        self,
        image: np.ndarray,
        ksize: int = 3,
        direction: str = "magnitude",
        **_: Any,
    ) -> np.ndarray:
        norm = _normalize_to_float32(image)
        gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=ksize)
        gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=ksize)
        if direction == "x":
            return np.abs(gx)
        elif direction == "y":
            return np.abs(gy)
        return np.sqrt(gx ** 2 + gy ** 2)


class ScharrFilter(ImageFilter):
    """Scharr filter — more rotation-invariant than Sobel 3×3."""

    @property
    def name(self) -> str:
        return "Scharr Edge"

    @property
    def category(self) -> str:
        return "Edge Detection"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("direction", "Direction", "choice", "magnitude",
                        choices=["magnitude", "x", "y"]),
        ]

    def _apply(
        self, image: np.ndarray, direction: str = "magnitude", **_: Any
    ) -> np.ndarray:
        norm = _normalize_to_float32(image)
        gx = cv2.Scharr(norm, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(norm, cv2.CV_32F, 0, 1)
        if direction == "x":
            return np.abs(gx)
        elif direction == "y":
            return np.abs(gy)
        return np.sqrt(gx ** 2 + gy ** 2)


class CannyFilter(ImageFilter):
    """
    Canny edge detector.

    Uses Gaussian smoothing then non-maximum suppression with hysteresis
    thresholding to produce thin, well-connected edges.
    Returns a binary float32 mask (0.0 or 1.0).
    """

    @property
    def name(self) -> str:
        return "Canny Edge"

    @property
    def category(self) -> str:
        return "Edge Detection"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("low_threshold", "Low threshold", "float", 0.05,
                        minimum=0.0, maximum=1.0, step=0.01,
                        tooltip="Lower hysteresis threshold (fraction of max)"),
            FilterParam("high_threshold", "High threshold", "float", 0.15,
                        minimum=0.0, maximum=1.0, step=0.01,
                        tooltip="Upper hysteresis threshold (fraction of max)"),
            FilterParam("sigma", "Gaussian sigma", "float", 1.0,
                        minimum=0.1, maximum=5.0, step=0.1,
                        tooltip="Sigma of the pre-smoothing Gaussian"),
        ]

    def _apply(
        self,
        image: np.ndarray,
        low_threshold: float = 0.05,
        high_threshold: float = 0.15,
        sigma: float = 1.0,
        **_: Any,
    ) -> np.ndarray:
        norm = _normalize_to_float32(image)
        # Convert to uint8 for OpenCV Canny
        u8 = (norm * 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(u8, (0, 0), sigma)
        lo = int(low_threshold * 255)
        hi = int(high_threshold * 255)
        edges = cv2.Canny(blurred, lo, hi)
        return edges.astype(np.float32) / 255.0


class LaplacianOfGaussianFilter(ImageFilter):
    """
    Laplacian of Gaussian (LoG) — Marr-Hildreth edge detector.

    First applies Gaussian smoothing, then the Laplacian operator.
    Zero-crossings mark edges.  Returns the LoG response (not zero-crossing map).
    """

    @property
    def name(self) -> str:
        return "Laplacian of Gaussian"

    @property
    def category(self) -> str:
        return "Edge Detection"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("sigma", "Gaussian sigma", "float", 1.0,
                        minimum=0.1, maximum=10.0, step=0.1,
                        tooltip="Sigma for pre-smoothing (larger = detects coarser edges)"),
        ]

    def _apply(
        self, image: np.ndarray, sigma: float = 1.0, **_: Any
    ) -> np.ndarray:
        norm = _normalize_to_float32(image)
        blurred = cv2.GaussianBlur(norm, (0, 0), sigma)
        log_response = cv2.Laplacian(blurred, cv2.CV_32F)
        return log_response


class PrewittFilter(ImageFilter):
    """Prewitt gradient filter — simple first-order edge detector."""

    @property
    def name(self) -> str:
        return "Prewitt Edge"

    @property
    def category(self) -> str:
        return "Edge Detection"

    @property
    def params(self) -> list[FilterParam]:
        return []

    def _apply(self, image: np.ndarray, **_: Any) -> np.ndarray:
        norm = _normalize_to_float32(image)
        kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
        ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
        gx = cv2.filter2D(norm, cv2.CV_32F, kx)
        gy = cv2.filter2D(norm, cv2.CV_32F, ky)
        return np.sqrt(gx ** 2 + gy ** 2)


class RobertsFilter(ImageFilter):
    """Roberts cross-gradient operator — fast, produces very thin edges."""

    @property
    def name(self) -> str:
        return "Roberts Edge"

    @property
    def category(self) -> str:
        return "Edge Detection"

    @property
    def params(self) -> list[FilterParam]:
        return []

    def _apply(self, image: np.ndarray, **_: Any) -> np.ndarray:
        norm = _normalize_to_float32(image)
        k1 = np.array([[1, 0], [0, -1]], dtype=np.float32)
        k2 = np.array([[0, 1], [-1, 0]], dtype=np.float32)
        g1 = cv2.filter2D(norm, cv2.CV_32F, k1)
        g2 = cv2.filter2D(norm, cv2.CV_32F, k2)
        return np.sqrt(g1 ** 2 + g2 ** 2)


class GradientMagnitudeFilter(ImageFilter):
    """First-order gradient magnitude using scipy's generic gradient."""

    @property
    def name(self) -> str:
        return "Gradient Magnitude"

    @property
    def category(self) -> str:
        return "Edge Detection"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("sigma", "Gaussian pre-smooth sigma", "float", 0.0,
                        minimum=0.0, maximum=5.0, step=0.1,
                        tooltip="Optional pre-smoothing sigma (0 = none)"),
        ]

    def _apply(
        self, image: np.ndarray, sigma: float = 0.0, **_: Any
    ) -> np.ndarray:
        img = image.copy()
        if sigma > 0:
            img = cv2.GaussianBlur(img, (0, 0), sigma)
        gy, gx = np.gradient(img)
        return np.sqrt(gx ** 2 + gy ** 2).astype(np.float32)
