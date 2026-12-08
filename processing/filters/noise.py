"""
processing/filters/noise.py
============================
Noise reduction filters.

Filters
-------
* GaussianFilter    — isotropic Gaussian blur (fast, separable)
* MedianFilter      — rank filter, preserves edges better than Gaussian
* BilateralFilter   — edge-preserving smoothing
* NLMeansFilter     — Non-local Means (best quality, slowest)
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.restoration import denoise_nl_means, estimate_sigma

from processing.base import FilterParam, ImageFilter


class GaussianFilter(ImageFilter):
    """Gaussian blur — smooths noise at the cost of edge sharpness."""

    @property
    def name(self) -> str:
        return "Gaussian Blur"

    @property
    def category(self) -> str:
        return "Noise Reduction"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("sigma", "Sigma", "float", 1.0,
                        minimum=0.1, maximum=10.0, step=0.1,
                        tooltip="Standard deviation of the Gaussian kernel (larger = more blur)"),
            FilterParam("kernel_size", "Kernel size", "int", 5,
                        minimum=3, maximum=31, step=2,
                        tooltip="Must be odd; set 0 to auto-compute from sigma"),
        ]

    def _apply(
        self, image: np.ndarray,
        sigma: float = 1.0,
        kernel_size: int = 5,
        **_: Any,
    ) -> np.ndarray:
        k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        # OpenCV GaussianBlur works on float32 directly
        return cv2.GaussianBlur(image, (k, k), sigmaX=sigma, sigmaY=sigma)


class MedianFilter(ImageFilter):
    """
    Median filter — excellent at removing salt-and-pepper noise while
    preserving edges.  Uses OpenCV's optimised implementation.
    """

    @property
    def name(self) -> str:
        return "Median Filter"

    @property
    def category(self) -> str:
        return "Noise Reduction"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("kernel_size", "Kernel size", "int", 3,
                        minimum=3, maximum=15, step=2,
                        tooltip="Neighbourhood size; must be odd"),
        ]

    def _apply(
        self, image: np.ndarray, kernel_size: int = 3, **_: Any
    ) -> np.ndarray:
        k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        # medianBlur requires uint8 or float32; float32 is fine
        return cv2.medianBlur(image, k)


class BilateralFilter(ImageFilter):
    """
    Bilateral filter — smooths noise while keeping edges sharp.
    Each pixel is replaced by a weighted average of its neighbours;
    the weights depend on both spatial distance and intensity similarity.
    """

    @property
    def name(self) -> str:
        return "Bilateral Filter"

    @property
    def category(self) -> str:
        return "Noise Reduction"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("diameter", "Diameter (px)", "int", 9,
                        minimum=3, maximum=25, step=2,
                        tooltip="Pixel neighbourhood diameter"),
            FilterParam("sigma_color", "Sigma colour", "float", 75.0,
                        minimum=1.0, maximum=500.0, step=5.0,
                        tooltip="Filter sigma in the colour/intensity space"),
            FilterParam("sigma_space", "Sigma space", "float", 75.0,
                        minimum=1.0, maximum=200.0, step=5.0,
                        tooltip="Filter sigma in coordinate space (pixels)"),
        ]

    def _apply(
        self,
        image: np.ndarray,
        diameter: int = 9,
        sigma_color: float = 75.0,
        sigma_space: float = 75.0,
        **_: Any,
    ) -> np.ndarray:
        # OpenCV bilateralFilter requires float32 or uint8
        return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)


class NLMeansFilter(ImageFilter):
    """
    Non-local Means denoising.

    Each pixel is replaced by a weighted average of pixels whose
    *patches* are similar, regardless of spatial distance.
    High quality but computationally expensive.
    """

    @property
    def name(self) -> str:
        return "NL-Means Denoising"

    @property
    def category(self) -> str:
        return "Noise Reduction"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("patch_size", "Patch size (px)", "int", 5,
                        minimum=3, maximum=11, step=2,
                        tooltip="Size of the patch used for comparison"),
            FilterParam("patch_distance", "Patch distance", "int", 6,
                        minimum=2, maximum=20, step=1,
                        tooltip="Max distance (px) to search for similar patches"),
            FilterParam("h_factor", "h factor", "float", 1.0,
                        minimum=0.1, maximum=5.0, step=0.1,
                        tooltip="Multiplier on auto-estimated noise; higher = more smoothing"),
        ]

    def _apply(
        self,
        image: np.ndarray,
        patch_size: int = 5,
        patch_distance: int = 6,
        h_factor: float = 1.0,
        **_: Any,
    ) -> np.ndarray:
        # Normalise to [0, 1] because skimage NL-Means expects this range
        vmin, vmax = float(image.min()), float(image.max())
        if vmax == vmin:
            return image.copy()
        norm = (image - vmin) / (vmax - vmin)

        sigma_est = float(estimate_sigma(norm, average_sigmas=True))
        h = sigma_est * h_factor

        denoised = denoise_nl_means(
            norm,
            h=h,
            patch_size=patch_size,
            patch_distance=patch_distance,
            fast_mode=True,
        )
        return denoised.astype(np.float32) * (vmax - vmin) + vmin
