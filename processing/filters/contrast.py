"""
processing/filters/contrast.py
================================
Contrast enhancement filters.

Filters
-------
* BrightnessFilter     — additive offset
* ContrastFilter       — multiplicative scaling around mean
* GammaFilter          — power-law (gamma) correction
* HistogramEqualFilter — full-range histogram equalisation
* CLAHEFilter          — Contrast Limited Adaptive Histogram Equalisation
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage import exposure

from processing.base import FilterParam, ImageFilter


class BrightnessFilter(ImageFilter):
    """Add a constant HU offset to every pixel."""

    @property
    def name(self) -> str:
        return "Brightness"

    @property
    def category(self) -> str:
        return "Contrast"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("offset", "Offset (HU)", "float", 0.0,
                        minimum=-2000.0, maximum=2000.0, step=10.0,
                        tooltip="Additive HU offset applied to every pixel"),
        ]

    def _apply(self, image: np.ndarray, offset: float = 0.0, **_: Any) -> np.ndarray:
        return image + offset


class ContrastFilter(ImageFilter):
    """Multiply pixel values around the image mean by a scale factor."""

    @property
    def name(self) -> str:
        return "Contrast"

    @property
    def category(self) -> str:
        return "Contrast"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("scale", "Scale factor", "float", 1.0,
                        minimum=0.1, maximum=5.0, step=0.1,
                        tooltip="Values > 1 increase contrast; < 1 decrease it"),
        ]

    def _apply(self, image: np.ndarray, scale: float = 1.0, **_: Any) -> np.ndarray:
        mean = float(image.mean())
        return (image - mean) * scale + mean


class GammaFilter(ImageFilter):
    """
    Power-law (gamma) correction.

    The image is normalised to [0, 1], gamma-corrected, then rescaled.
    Values < 1 brighten; > 1 darken.
    """

    @property
    def name(self) -> str:
        return "Gamma Correction"

    @property
    def category(self) -> str:
        return "Contrast"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("gamma", "Gamma", "float", 1.0,
                        minimum=0.01, maximum=10.0, step=0.05,
                        tooltip="Gamma exponent (< 1 brightens, > 1 darkens)"),
        ]

    def _apply(self, image: np.ndarray, gamma: float = 1.0, **_: Any) -> np.ndarray:
        vmin, vmax = float(image.min()), float(image.max())
        if vmax == vmin:
            return image.copy()
        normalised = (image - vmin) / (vmax - vmin)
        corrected = np.power(np.clip(normalised, 0.0, 1.0), gamma)
        return corrected * (vmax - vmin) + vmin


class HistogramEqualFilter(ImageFilter):
    """Full-range histogram equalisation (maps values to a uniform distribution)."""

    @property
    def name(self) -> str:
        return "Histogram Equalisation"

    @property
    def category(self) -> str:
        return "Contrast"

    @property
    def params(self) -> list[FilterParam]:
        return []   # no parameters

    def _apply(self, image: np.ndarray, **_: Any) -> np.ndarray:
        vmin, vmax = float(image.min()), float(image.max())
        if vmax == vmin:
            return image.copy()
        # skimage equalize_hist works on [0,1]
        normalised = (image - vmin) / (vmax - vmin)
        equalised = exposure.equalize_hist(normalised)
        return equalised * (vmax - vmin) + vmin


class CLAHEFilter(ImageFilter):
    """
    Contrast Limited Adaptive Histogram Equalisation.

    Divides the image into tiles and applies local histogram equalisation
    with an upper clipping limit to suppress noise amplification.
    Implemented via OpenCV for performance.
    """

    @property
    def name(self) -> str:
        return "CLAHE"

    @property
    def category(self) -> str:
        return "Contrast"

    @property
    def params(self) -> list[FilterParam]:
        return [
            FilterParam("clip_limit", "Clip limit", "float", 2.0,
                        minimum=0.5, maximum=20.0, step=0.5,
                        tooltip="Higher values allow more local contrast"),
            FilterParam("tile_size", "Tile size (px)", "int", 8,
                        minimum=2, maximum=64, step=2,
                        tooltip="Size of each local tile in pixels"),
        ]

    def _apply(
        self, image: np.ndarray,
        clip_limit: float = 2.0,
        tile_size: int = 8,
        **_: Any,
    ) -> np.ndarray:
        vmin, vmax = float(image.min()), float(image.max())
        if vmax == vmin:
            return image.copy()
        # Normalise to uint16 for OpenCV CLAHE
        norm = ((image - vmin) / (vmax - vmin) * 65535).astype(np.uint16)
        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(tile_size, tile_size),
        )
        result_u16 = clahe.apply(norm)
        return result_u16.astype(np.float32) / 65535.0 * (vmax - vmin) + vmin
