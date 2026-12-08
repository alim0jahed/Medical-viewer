"""
measurements/tools.py
======================
Concrete measurement tool implementations.

Tools
-----
* DistanceTool       — Euclidean distance between two points (mm)
* AngleTool          — angle at the vertex of three points (degrees)
* RectROITool        — axis-aligned rectangle: area, mean/std HU
* EllipseROITool     — ellipse: area, mean/std HU
* CircleROITool      — circle defined by centre + radius point
* PolygonROITool     — arbitrary polygon (≥3 points)
* HUSamplerTool      — single-point HU value + tissue classification

All tools work in pixel-space (row, col) with voxel spacing applied
where physical units are needed.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from core.exceptions import InsufficientPointsError
from core.interfaces import IMeasurementTool
from core.logger import get_logger

log = get_logger(__name__)

# Hounsfield Unit tissue classification table
_HU_TISSUE: list[tuple[float, float, str]] = [
    (-1000, -950, "Air"),
    (-950,  -700, "Lung"),
    (-700,  -200, "Fat"),
    (-200,    20, "Water / Fluid"),
    (  20,   100, "Soft Tissue"),
    ( 100,   400, "Fibrous / Cartilage"),
    ( 400,  1000, "Bone (cancellous)"),
    (1000,  3000, "Bone (cortical)"),
]


def classify_hu(hu: float) -> str:
    """Return a tissue label for the given HU value."""
    for lo, hi, label in _HU_TISSUE:
        if lo <= hu < hi:
            return label
    return "Unknown"


# ============================================================================
# Measurement result
# ============================================================================

@dataclass
class MeasurementResult:
    """Standardised result returned by every tool."""

    tool_name: str
    measurement_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    value: float = 0.0
    unit: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """Human-readable one-liner."""
        parts = [f"{self.tool_name}: {self.value:.2f} {self.unit}"]
        for k, v in self.extra.items():
            if isinstance(v, float):
                parts.append(f"{k}: {v:.2f}")
            else:
                parts.append(f"{k}: {v}")
        return "  |  ".join(parts)


# ============================================================================
# Base class
# ============================================================================

class MeasurementTool(IMeasurementTool):
    """Abstract base for all measurement tools."""

    @property
    def icon_name(self) -> str:
        return "measure"

    def compute(self, *points: tuple[float, float], **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError


# ============================================================================
# Point types
# ============================================================================

Point2D = tuple[float, float]   # (row, col) in pixel space


# ============================================================================
# Distance
# ============================================================================

class DistanceTool(MeasurementTool):
    """Euclidean distance between two pixels, scaled to mm."""

    @property
    def name(self) -> str:
        return "Distance"

    @property
    def icon_name(self) -> str:
        return "ruler"

    def compute(  # type: ignore[override]
        self,
        p1: Point2D,
        p2: Point2D,
        row_spacing: float = 1.0,
        col_spacing: float = 1.0,
    ) -> MeasurementResult:
        """
        Parameters
        ----------
        p1, p2 : (row, col) pixel coordinates
        row_spacing, col_spacing : mm per pixel in each axis
        """
        dr = (p2[0] - p1[0]) * row_spacing
        dc = (p2[1] - p1[1]) * col_spacing
        dist_mm = math.sqrt(dr ** 2 + dc ** 2)
        result = MeasurementResult(
            tool_name=self.name,
            value=round(dist_mm, 2),
            unit="mm",
            extra={"dx_mm": round(abs(dc), 2), "dy_mm": round(abs(dr), 2)},
        )
        log.debug("Distance: {:.2f} mm", dist_mm)
        return result


# ============================================================================
# Angle
# ============================================================================

class AngleTool(MeasurementTool):
    """Angle at the vertex p2 formed by rays p2→p1 and p2→p3."""

    @property
    def name(self) -> str:
        return "Angle"

    @property
    def icon_name(self) -> str:
        return "angle"

    def compute(  # type: ignore[override]
        self,
        p1: Point2D,
        p2: Point2D,   # vertex
        p3: Point2D,
    ) -> MeasurementResult:
        v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]], dtype=float)
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]], dtype=float)
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return MeasurementResult(tool_name=self.name, value=0.0, unit="°")
        cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        angle_deg = math.degrees(math.acos(cos_a))
        return MeasurementResult(
            tool_name=self.name,
            value=round(angle_deg, 2),
            unit="°",
        )


# ============================================================================
# ROI base
# ============================================================================

class _ROIBase(MeasurementTool):
    """Shared statistics helpers for region-of-interest tools."""

    @staticmethod
    def _roi_stats(
        image: np.ndarray, mask: np.ndarray
    ) -> dict[str, float]:
        """Compute HU statistics over pixels where mask is True."""
        pixels = image[mask]
        if pixels.size == 0:
            return {"mean_hu": 0.0, "std_hu": 0.0, "min_hu": 0.0,
                    "max_hu": 0.0, "pixel_count": 0}
        return {
            "mean_hu": round(float(pixels.mean()), 1),
            "std_hu":  round(float(pixels.std()),  1),
            "min_hu":  round(float(pixels.min()),  1),
            "max_hu":  round(float(pixels.max()),  1),
            "pixel_count": int(pixels.size),
            "tissue": classify_hu(float(pixels.mean())),
        }


# ============================================================================
# Rectangle ROI
# ============================================================================

class RectROITool(_ROIBase):
    """Axis-aligned rectangle ROI — area and HU statistics."""

    @property
    def name(self) -> str:
        return "Rectangle ROI"

    def compute(  # type: ignore[override]
        self,
        p1: Point2D,          # top-left
        p2: Point2D,          # bottom-right
        image: Optional[np.ndarray] = None,
        row_spacing: float = 1.0,
        col_spacing: float = 1.0,
    ) -> MeasurementResult:
        r1, c1 = int(min(p1[0], p2[0])), int(min(p1[1], p2[1]))
        r2, c2 = int(max(p1[0], p2[0])), int(max(p1[1], p2[1]))
        h_mm = (r2 - r1) * row_spacing
        w_mm = (c2 - c1) * col_spacing
        area_mm2 = h_mm * w_mm

        extra: dict[str, Any] = {
            "width_mm": round(w_mm, 2),
            "height_mm": round(h_mm, 2),
        }
        if image is not None and image.ndim == 2:
            mask = np.zeros(image.shape, dtype=bool)
            mask[r1:r2, c1:c2] = True
            extra.update(self._roi_stats(image, mask))

        return MeasurementResult(
            tool_name=self.name,
            value=round(area_mm2, 2),
            unit="mm²",
            extra=extra,
        )


# ============================================================================
# Ellipse ROI
# ============================================================================

class EllipseROITool(_ROIBase):
    """Ellipse ROI defined by bounding rectangle."""

    @property
    def name(self) -> str:
        return "Ellipse ROI"

    def compute(  # type: ignore[override]
        self,
        p1: Point2D,
        p2: Point2D,
        image: Optional[np.ndarray] = None,
        row_spacing: float = 1.0,
        col_spacing: float = 1.0,
    ) -> MeasurementResult:
        r1, c1 = int(min(p1[0], p2[0])), int(min(p1[1], p2[1]))
        r2, c2 = int(max(p1[0], p2[0])), int(max(p1[1], p2[1]))
        a_px = (c2 - c1) / 2.0   # semi-axis (cols)
        b_px = (r2 - r1) / 2.0   # semi-axis (rows)
        a_mm = a_px * col_spacing
        b_mm = b_px * row_spacing
        area_mm2 = math.pi * a_mm * b_mm

        extra: dict[str, Any] = {
            "semi_a_mm": round(a_mm, 2),
            "semi_b_mm": round(b_mm, 2),
        }

        if image is not None and image.ndim == 2:
            rows_arr, cols_arr = np.ogrid[: image.shape[0], : image.shape[1]]
            cr = (r1 + r2) / 2.0
            cc = (c1 + c2) / 2.0
            if a_px > 0 and b_px > 0:
                mask = (
                    ((rows_arr - cr) / b_px) ** 2 +
                    ((cols_arr - cc) / a_px) ** 2
                ) <= 1.0
            else:
                mask = np.zeros(image.shape, dtype=bool)
            extra.update(self._roi_stats(image, mask))

        return MeasurementResult(
            tool_name=self.name,
            value=round(area_mm2, 2),
            unit="mm²",
            extra=extra,
        )


# ============================================================================
# Circle ROI
# ============================================================================

class CircleROITool(_ROIBase):
    """Circle ROI defined by centre point and a radius point."""

    @property
    def name(self) -> str:
        return "Circle ROI"

    def compute(  # type: ignore[override]
        self,
        centre: Point2D,
        edge: Point2D,
        image: Optional[np.ndarray] = None,
        row_spacing: float = 1.0,
        col_spacing: float = 1.0,
    ) -> MeasurementResult:
        dr = (edge[0] - centre[0]) * row_spacing
        dc = (edge[1] - centre[1]) * col_spacing
        radius_mm = math.sqrt(dr ** 2 + dc ** 2)
        area_mm2 = math.pi * radius_mm ** 2

        extra: dict[str, Any] = {"radius_mm": round(radius_mm, 2)}

        if image is not None and image.ndim == 2:
            rows_arr, cols_arr = np.ogrid[: image.shape[0], : image.shape[1]]
            r_px = math.sqrt(
                (edge[0] - centre[0]) ** 2 + (edge[1] - centre[1]) ** 2
            )
            mask = (
                (rows_arr - centre[0]) ** 2 + (cols_arr - centre[1]) ** 2
            ) <= r_px ** 2
            extra.update(self._roi_stats(image, mask))

        return MeasurementResult(
            tool_name=self.name,
            value=round(area_mm2, 2),
            unit="mm²",
            extra=extra,
        )


# ============================================================================
# Polygon ROI
# ============================================================================

class PolygonROITool(_ROIBase):
    """Arbitrary polygon ROI — at least 3 points required."""

    @property
    def name(self) -> str:
        return "Polygon ROI"

    def compute(  # type: ignore[override]
        self,
        *points: Point2D,
        image: Optional[np.ndarray] = None,
        row_spacing: float = 1.0,
        col_spacing: float = 1.0,
    ) -> MeasurementResult:
        if len(points) < 3:
            raise InsufficientPointsError(self.name, 3, len(points))

        # Shoelace formula for area in pixel space
        pts = np.array(points, dtype=float)
        r, c = pts[:, 0], pts[:, 1]
        area_px2 = 0.5 * abs(
            np.dot(r, np.roll(c, 1)) - np.dot(c, np.roll(r, 1))
        )
        area_mm2 = area_px2 * row_spacing * col_spacing

        extra: dict[str, Any] = {"vertices": len(points)}

        if image is not None and image.ndim == 2:
            import cv2
            mask = np.zeros(image.shape, dtype=np.uint8)
            poly_pts = np.array([[int(p[1]), int(p[0])] for p in points])
            cv2.fillPoly(mask, [poly_pts], 1)
            extra.update(self._roi_stats(image, mask.astype(bool)))

        return MeasurementResult(
            tool_name=self.name,
            value=round(area_mm2, 2),
            unit="mm²",
            extra=extra,
        )


# ============================================================================
# HU Sampler
# ============================================================================

class HUSamplerTool(MeasurementTool):
    """Sample the HU value at a single pixel and classify the tissue."""

    @property
    def name(self) -> str:
        return "HU Sampler"

    @property
    def icon_name(self) -> str:
        return "eyedropper"

    def compute(  # type: ignore[override]
        self,
        point: Point2D,
        image: Optional[np.ndarray] = None,
    ) -> MeasurementResult:
        hu = 0.0
        if image is not None and image.ndim == 2:
            r = max(0, min(int(point[0]), image.shape[0] - 1))
            c = max(0, min(int(point[1]), image.shape[1] - 1))
            hu = float(image[r, c])

        return MeasurementResult(
            tool_name=self.name,
            value=round(hu, 1),
            unit="HU",
            extra={"tissue": classify_hu(hu)},
        )


# ============================================================================
# Registry of all tools
# ============================================================================

ALL_MEASUREMENT_TOOLS: list[MeasurementTool] = [
    DistanceTool(),
    AngleTool(),
    RectROITool(),
    EllipseROITool(),
    CircleROITool(),
    PolygonROITool(),
    HUSamplerTool(),
]

TOOL_BY_NAME: dict[str, MeasurementTool] = {t.name: t for t in ALL_MEASUREMENT_TOOLS}
