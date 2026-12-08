"""
segmentation/algorithms.py
===========================
Segmentation algorithm implementations.

Algorithms
----------
* ThresholdSegmentation     — binary HU range mask
* RegionGrowingSegmentation — flood-fill from seed point
* WatershedSegmentation     — marker-based watershed
* ConnectedComponentsSegm   — label connected foreground blobs
* MorphologicalCleanup      — post-process any binary mask
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from core.exceptions import SegmentationError
from core.interfaces import ISegmentationAlgorithm
from core.logger import get_logger

log = get_logger(__name__)


# ============================================================================
# Threshold segmentation
# ============================================================================

class ThresholdSegmentation(ISegmentationAlgorithm):
    """
    Binary segmentation by HU range.

    Pixels with HU in [low, high] are labelled 1; everything else is 0.
    """

    @property
    def name(self) -> str:
        return "Threshold"

    def segment(
        self,
        volume: np.ndarray,
        low: float = -200.0,
        high: float = 400.0,
        **_: Any,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        volume : 2-D or 3-D float32 HU array.
        low    : lower HU bound (inclusive).
        high   : upper HU bound (inclusive).
        """
        mask = ((volume >= low) & (volume <= high)).astype(np.uint8)
        log.debug(
            "ThresholdSegmentation: {} voxels labelled ({:.1f}%)",
            int(mask.sum()),
            100.0 * mask.mean(),
        )
        return mask


# ============================================================================
# Region growing
# ============================================================================

class RegionGrowingSegmentation(ISegmentationAlgorithm):
    """
    3-D flood-fill region growing from a seed voxel.

    Starting from *seed*, expands to neighbours whose HU values are within
    *tolerance* of the seed HU.  Uses a BFS queue for efficiency.
    """

    @property
    def name(self) -> str:
        return "Region Growing"

    def segment(
        self,
        volume: np.ndarray,
        seed: tuple[int, int, int] = (0, 0, 0),
        tolerance: float = 50.0,
        max_voxels: int = 500_000,
        **_: Any,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        volume    : 3-D float32 HU array (slices, rows, cols).
        seed      : (slice, row, col) starting voxel.
        tolerance : HU tolerance; neighbours within ±tolerance are included.
        max_voxels: Safety limit on region size.
        """
        if volume.ndim not in (2, 3):
            raise SegmentationError("Region growing requires 2-D or 3-D volume")

        shape = volume.shape
        mask = np.zeros(shape, dtype=np.uint8)
        seed_hu = float(volume[seed])
        lo = seed_hu - tolerance
        hi = seed_hu + tolerance

        visited: set[tuple] = set()
        queue: list[tuple] = [seed]
        visited.add(seed)
        count = 0

        # 6-connectivity for 3-D; 4-connectivity for 2-D
        if volume.ndim == 3:
            offsets = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
        else:
            offsets = [(1,0),(0,1),(-1,0),(0,-1)]

        while queue and count < max_voxels:
            current = queue.pop(0)
            mask[current] = 1
            count += 1
            for off in offsets:
                nb = tuple(current[i] + off[i] for i in range(len(off)))
                if nb in visited:
                    continue
                if any(nb[i] < 0 or nb[i] >= shape[i] for i in range(len(shape))):
                    continue
                visited.add(nb)
                if lo <= float(volume[nb]) <= hi:
                    queue.append(nb)

        log.debug("RegionGrowing: {} voxels grown from seed={}", count, seed)
        return mask


# ============================================================================
# Watershed segmentation
# ============================================================================

class WatershedSegmentation(ISegmentationAlgorithm):
    """
    Marker-based watershed segmentation on a 2-D slice.

    Automatically places markers at local intensity maxima of the
    Euclidean distance transform of a foreground mask.
    Returns a multi-label uint8 map.
    """

    @property
    def name(self) -> str:
        return "Watershed"

    def segment(
        self,
        volume: np.ndarray,
        threshold: float = 0.0,
        min_distance: int = 10,
        compactness: float = 0.001,
        **_: Any,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        volume       : 2-D float32 HU slice.
        threshold    : HU cutoff to binarise foreground.
        min_distance : Minimum pixel distance between watershed markers.
        compactness  : Higher = more compact (circular) segments.
        """
        if volume.ndim != 2:
            raise SegmentationError("Watershed currently operates on 2-D slices only")

        # Binary foreground mask
        binary = (volume > threshold).astype(bool)

        # Distance transform → local maxima → markers
        distance = ndi.distance_transform_edt(binary)
        coords = peak_local_max(
            distance,
            min_distance=min_distance,
            labels=binary,
        )
        marker_mask = np.zeros(distance.shape, dtype=bool)
        marker_mask[tuple(coords.T)] = True
        markers, _ = ndi.label(marker_mask)

        labels = watershed(-distance, markers, mask=binary, compactness=compactness)
        n_labels = int(labels.max())
        log.debug("Watershed: {} segments found", n_labels)

        # Clip to uint8 (max 255 labels)
        return np.clip(labels, 0, 255).astype(np.uint8)


# ============================================================================
# Connected components
# ============================================================================

class ConnectedComponentsSegmentation(ISegmentationAlgorithm):
    """
    Label connected foreground blobs after binary thresholding.

    Small blobs below *min_size* pixels are removed.
    Returns a label image (uint8, max 255 labels).
    """

    @property
    def name(self) -> str:
        return "Connected Components"

    def segment(
        self,
        volume: np.ndarray,
        threshold: float = 0.0,
        min_size: int = 50,
        connectivity: int = 8,
        **_: Any,
    ) -> np.ndarray:
        if volume.ndim != 2:
            raise SegmentationError("ConnectedComponents operates on 2-D slices only")

        binary = (volume > threshold).astype(np.uint8) * 255
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=connectivity
        )

        # Filter small components (label 0 = background)
        clean = np.zeros_like(labels, dtype=np.uint8)
        label_idx = 1
        for comp_id in range(1, n_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area >= min_size:
                clean[labels == comp_id] = min(label_idx, 255)
                label_idx += 1

        log.debug("ConnectedComponents: {} components kept (min_size={})",
                  label_idx - 1, min_size)
        return clean


# ============================================================================
# Morphological cleanup
# ============================================================================

class MorphologicalCleanup(ISegmentationAlgorithm):
    """
    Post-process a binary segmentation mask with morphological operations.

    Applies opening (removes noise) then closing (fills holes).
    """

    @property
    def name(self) -> str:
        return "Morphological Cleanup"

    def segment(
        self,
        volume: np.ndarray,
        open_radius: int = 2,
        close_radius: int = 4,
        **_: Any,
    ) -> np.ndarray:
        if volume.ndim != 2:
            raise SegmentationError("MorphologicalCleanup operates on 2-D masks")

        binary = (volume > 0).astype(np.uint8)

        def _kernel(r: int) -> np.ndarray:
            sz = max(1, r) * 2 + 1
            return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sz, sz))

        result = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _kernel(open_radius))
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, _kernel(close_radius))
        return result


# ============================================================================
# Registry
# ============================================================================

ALL_SEGMENTATION_ALGORITHMS: list[ISegmentationAlgorithm] = [
    ThresholdSegmentation(),
    RegionGrowingSegmentation(),
    WatershedSegmentation(),
    ConnectedComponentsSegmentation(),
    MorphologicalCleanup(),
]

ALGORITHM_BY_NAME: dict[str, ISegmentationAlgorithm] = {
    a.name: a for a in ALL_SEGMENTATION_ALGORITHMS
}
