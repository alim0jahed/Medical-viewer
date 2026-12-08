"""
segmentation/mask_store.py
===========================
Multi-label segmentation mask store.

Manages up to N label layers; each label has a name, colour, and opacity.
Provides helpers for compositing masks onto slice images as coloured overlays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.events import SegmentationUpdatedEvent, event_bus
from core.exceptions import InvalidLabelError
from core.logger import get_logger

log = get_logger(__name__)

MAX_LABELS = 16

# Default label colours (RGBA, 0-255)
_DEFAULT_COLORS: list[tuple[int, int, int, int]] = [
    (255,  85,  85, 160),   # 1 — red
    ( 85, 255,  85, 160),   # 2 — green
    ( 85, 170, 255, 160),   # 3 — blue
    (255, 212,  85, 160),   # 4 — yellow
    (212,  85, 255, 160),   # 5 — purple
    ( 85, 255, 212, 160),   # 6 — cyan
    (255, 170,  85, 160),   # 7 — orange
    (170, 255,  85, 160),   # 8 — lime
    (255,  85, 170, 160),   # 9 — pink
    ( 85, 212, 255, 160),   # 10 — sky blue
    (255, 128,   0, 160),   # 11 — deep orange
    (  0, 200, 100, 160),   # 12 — teal
    (180,   0, 255, 160),   # 13 — violet
    (255,   0, 128, 160),   # 14 — hot pink
    (100, 180,  50, 160),   # 15 — olive
    (  0, 128, 255, 160),   # 16 — cobalt
]


@dataclass
class LabelInfo:
    """Metadata for one segmentation label."""

    label_id: int           # 1-based
    name: str
    color: tuple[int, int, int, int]   # RGBA
    opacity: float = 0.5
    visible: bool = True


class MaskStore:
    """
    Stores one uint8 label map per slice index (or one for the whole volume).

    The label map has the same (rows, cols) shape as the image slices.
    Label value 0 = background (transparent); 1..N = foreground labels.
    """

    def __init__(self) -> None:
        self._masks: dict[int, np.ndarray] = {}   # slice_index → 2-D uint8
        self._volume_mask: Optional[np.ndarray] = None   # 3-D uint8
        self._labels: dict[int, LabelInfo] = {}
        self._active_label: int = 1
        self._shape: Optional[tuple[int, int]] = None

        # Initialise default labels
        for i in range(1, MAX_LABELS + 1):
            self._labels[i] = LabelInfo(
                label_id=i,
                name=f"Label {i}",
                color=_DEFAULT_COLORS[i - 1],
            )

    # ── Shape ─────────────────────────────────────────────────────────────────

    def set_shape(self, rows: int, cols: int) -> None:
        """Set the expected 2-D shape for masks; clears existing data."""
        self._shape = (rows, cols)
        self._masks.clear()
        self._volume_mask = None

    # ── Active label ──────────────────────────────────────────────────────────

    @property
    def active_label(self) -> int:
        return self._active_label

    @active_label.setter
    def active_label(self, label_id: int) -> None:
        if label_id < 1 or label_id > MAX_LABELS:
            raise InvalidLabelError(label_id, MAX_LABELS)
        self._active_label = label_id

    # ── Mask access ───────────────────────────────────────────────────────────

    def get_mask(self, slice_index: int) -> np.ndarray:
        """Return the mask for *slice_index*, creating an empty one if absent."""
        if slice_index not in self._masks:
            if self._shape is None:
                raise RuntimeError("MaskStore shape not set — call set_shape() first")
            self._masks[slice_index] = np.zeros(self._shape, dtype=np.uint8)
        return self._masks[slice_index]

    def set_mask(self, slice_index: int, mask: np.ndarray, label_id: int = 1) -> None:
        """
        Write a binary mask to *slice_index*, assigning *label_id* to foreground.

        Parameters
        ----------
        slice_index : int
        mask        : 2-D uint8/bool array; non-zero = foreground
        label_id    : label to assign (replaces existing label_id pixels)
        """
        if label_id < 1 or label_id > MAX_LABELS:
            raise InvalidLabelError(label_id, MAX_LABELS)

        target = self.get_mask(slice_index)
        # Clear old pixels belonging to this label
        target[target == label_id] = 0
        # Write new label
        target[mask.astype(bool)] = label_id
        event_bus.emit(SegmentationUpdatedEvent(label_id=label_id))
        log.debug("Mask written: slice={} label={} pixels={}",
                  slice_index, label_id, int(mask.astype(bool).sum()))

    def paint(
        self,
        slice_index: int,
        row: int,
        col: int,
        radius: int = 5,
        erase: bool = False,
    ) -> None:
        """Paint a circular brush at (row, col) with the active label."""
        target = self.get_mask(slice_index)
        rows_arr, cols_arr = np.ogrid[: target.shape[0], : target.shape[1]]
        circle = (rows_arr - row) ** 2 + (cols_arr - col) ** 2 <= radius ** 2
        target[circle] = 0 if erase else self._active_label
        event_bus.emit(SegmentationUpdatedEvent(label_id=self._active_label))

    def clear_slice(self, slice_index: int) -> None:
        """Erase all labels from slice *slice_index*."""
        if slice_index in self._masks:
            self._masks[slice_index][:] = 0
            event_bus.emit(SegmentationUpdatedEvent(label_id=0))

    def clear_all(self) -> None:
        """Erase all labels on all slices."""
        self._masks.clear()
        self._volume_mask = None
        event_bus.emit(SegmentationUpdatedEvent(label_id=0))

    # ── Overlay rendering ─────────────────────────────────────────────────────

    def overlay_on_slice(
        self,
        slice_rgb: np.ndarray,   # (H, W, 3) uint8
        slice_index: int,
    ) -> np.ndarray:
        """
        Composite the segmentation overlay on top of *slice_rgb*.

        Returns
        -------
        np.ndarray of shape (H, W, 3), dtype uint8.
        """
        if slice_index not in self._masks:
            return slice_rgb

        mask = self._masks[slice_index]
        output = slice_rgb.copy()

        for label_id, info in self._labels.items():
            if not info.visible:
                continue
            pixels = mask == label_id
            if not pixels.any():
                continue
            r, g, b, _ = info.color
            alpha = info.opacity
            output[pixels] = (
                output[pixels] * (1.0 - alpha) +
                np.array([r, g, b], dtype=float) * alpha
            ).astype(np.uint8)

        return output

    # ── Label metadata ────────────────────────────────────────────────────────

    def get_label_info(self, label_id: int) -> LabelInfo:
        return self._labels[label_id]

    def set_label_name(self, label_id: int, name: str) -> None:
        self._labels[label_id].name = name

    def set_label_color(
        self, label_id: int, color: tuple[int, int, int, int]
    ) -> None:
        self._labels[label_id].color = color

    def set_label_visible(self, label_id: int, visible: bool) -> None:
        self._labels[label_id].visible = visible

    def all_labels(self) -> list[LabelInfo]:
        return list(self._labels.values())
