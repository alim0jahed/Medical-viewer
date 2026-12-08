"""
ui/widgets/slice_viewer.py
===========================
Interactive 2-D slice viewer — updated for Phases 7-10.

New signals:
  became_active(SliceViewerWidget) — emitted on first click, sets active viewer
  slice_rendered(np.ndarray)       — emitted after each repaint with raw HU slice
New slots / API:
  show_overlay(image)              — display a processed/filter image
  set_measurement_tool(name)       — switch active measurement tool
"""

from __future__ import annotations
from typing import Optional

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, Qt, Signal
from PySide6.QtGui import (
    QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from core.events import SliceChangedEvent, WindowLevelChangedEvent, event_bus
from core.exceptions import InvalidPlaneError
from core.logger import get_logger
from dicom.volume_builder import apply_window_level
from measurements.manager import MeasurementManager
from measurements.tools import TOOL_BY_NAME, MeasurementResult
from services.dicom_service import DicomService

log = get_logger(__name__)

_ORIENT = {
    "axial":    ("A","P","R","L"),
    "coronal":  ("S","I","R","L"),
    "sagittal": ("S","I","A","P"),
}
_COLORS = {"axial":"#FF6B6B","coronal":"#4ECDC4","sagittal":"#45B7D1"}


def _to_qimage(arr: np.ndarray) -> QImage:
    h, w = arr.shape
    c = np.ascontiguousarray(arr)
    return QImage(c.data, w, h, w, QImage.Format_Grayscale8).copy()


class SliceViewerWidget(QWidget):
    pixel_info_changed = Signal(str)
    became_active      = Signal(object)
    slice_rendered     = Signal(object)   # np.ndarray

    def __init__(
        self,
        plane: str,
        dicom_service: DicomService,
        measurement_manager: MeasurementManager,
        parent: QWidget | None = None,
    ) -> None:
        if plane not in ("axial","coronal","sagittal"):
            raise InvalidPlaneError(plane)
        super().__init__(parent)
        self._plane = plane
        self._service = dicom_service
        self._mm = measurement_manager

        self._volume:  Optional[np.ndarray] = None
        self._spacing: tuple[float,float,float] = (1.,1.,1.)
        self._window:  float = 400.
        self._level:   float = 40.
        self._slice_index: int = 0
        self._max_index:   int = 0

        self._zoom: float = 1.
        self._pan:  QPointF = QPointF(0,0)
        self._last_mouse: Optional[QPoint] = None
        self._is_active: bool = False

        self._cached_qimage: Optional[QImage] = None
        self._cache_valid:   bool = False
        self._overlay_image: Optional[np.ndarray] = None  # processed slice

        self._active_tool: str = "Distance"
        self._click_points: list[tuple[float,float]] = []

        self.setObjectName("SliceViewer")
        self.setMinimumSize(200,200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)

        event_bus.subscribe(WindowLevelChangedEvent, self._on_wl_changed)
        event_bus.subscribe(SliceChangedEvent, self._on_slice_ext)

    # ── Public API ────────────────────────────────────────────────────────────

    def set_volume(self, volume, spacing=(1.,1.,1.), window=400., level=40.):
        self._volume = volume
        self._spacing = spacing
        self._window = window
        self._level = level
        self._zoom = 1.; self._pan = QPointF(0,0)
        self._cache_valid = False
        self._overlay_image = None
        self._click_points = []
        self._max_index = self._get_max()
        self._slice_index = self._max_index // 2
        self.update()

    def set_window_level(self, w, l):
        self._window = w; self._level = l
        self._cache_valid = False
        self.update()

    def set_slice(self, idx):
        if self._volume is None: return
        c = max(0, min(idx, self._max_index))
        if c != self._slice_index:
            self._slice_index = c
            self._cache_valid = False
            self._overlay_image = None
            self.update()

    def show_overlay(self, image: np.ndarray):
        """Display a processed image (same shape as current slice)."""
        self._overlay_image = image.copy()
        self._cache_valid = False
        self.update()

    def set_measurement_tool(self, tool_name: str):
        self._active_tool = tool_name
        self._click_points = []

    # ── Painting ──────────────────────────────────────────────────────────────

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        p.fillRect(0,0,w,h,QColor("#000"))

        if self._volume is None:
            self._draw_empty(p,w,h)
        else:
            qi = self._get_qimage()
            if qi:
                p.drawImage(self._dest(qi,w,h), qi)
            self._draw_overlays(p,w,h)

        self._draw_border(p,w,h)
        p.end()

        if self._volume is not None:
            raw = self._extract()
            self.slice_rendered.emit(raw)

    def _get_qimage(self) -> Optional[QImage]:
        if self._cache_valid and self._cached_qimage:
            return self._cached_qimage
        if self._volume is None:
            return None

        if self._overlay_image is not None:
            src = self._overlay_image
            # Normalise overlay to display range
            vmin, vmax = src.min(), src.max()
            if vmax > vmin:
                u8 = ((src - vmin)/(vmax-vmin)*255).astype(np.uint8)
            else:
                u8 = np.zeros_like(src, dtype=np.uint8)
        else:
            src = self._extract()
            u8 = apply_window_level(src, self._window, self._level)

        self._cached_qimage = _to_qimage(u8)
        self._cache_valid = True
        return self._cached_qimage

    def _extract(self) -> np.ndarray:
        v, i = self._volume, self._slice_index
        if self._plane == "axial":    return v[i,:,:]
        elif self._plane == "coronal": return v[:,i,:]
        else:                          return v[:,:,i]

    def _dest(self, img: QImage, ww:int, wh:int) -> QRect:
        iw,ih = img.width(), img.height()
        s = min(ww/iw, wh/ih) * self._zoom
        dw,dh = int(iw*s), int(ih*s)
        x = (ww-dw)//2 + int(self._pan.x())
        y = (wh-dh)//2 + int(self._pan.y())
        return QRect(x,y,dw,dh)

    def _draw_empty(self, p, w, h):
        p.setFont(QFont("Segoe UI",12))
        p.setPen(QColor("#404040"))
        p.drawText(QRect(0,0,w,h), Qt.AlignCenter,
                   f"{self._plane.upper()}\n\nOpen a DICOM folder to begin")

    def _draw_overlays(self, p, w, h):
        # Orientation labels
        top,bot,left,right = _ORIENT[self._plane]
        p.setFont(QFont("Segoe UI",10,QFont.Bold))
        p.setPen(QColor("#FFFF00"))
        fm = p.fontMetrics(); m = 8
        p.drawText(QRect(0,m,w,fm.height()), Qt.AlignHCenter|Qt.AlignTop, top)
        p.drawText(QRect(0,h-fm.height()-m,w,fm.height()), Qt.AlignHCenter|Qt.AlignTop, bot)
        p.drawText(QRect(m,0,fm.horizontalAdvance(left)+4,h), Qt.AlignVCenter|Qt.AlignLeft, left)
        rw = fm.horizontalAdvance(right)+4
        p.drawText(QRect(w-rw-m,0,rw,h), Qt.AlignVCenter|Qt.AlignLeft, right)

        # Slice info
        p.setFont(QFont("Segoe UI",9)); p.setPen(QColor("#CCC"))
        fm = p.fontMetrics(); m = 6
        p.drawText(m, m+fm.ascent(), self._plane.upper())
        overlay_tag = " [Processed]" if self._overlay_image is not None else ""
        p.drawText(m, h-m-fm.descent(),
                   f"Slice: {self._slice_index+1}/{self._max_index+1}{overlay_tag}")
        wl = f"W:{self._window:.0f}  L:{self._level:.0f}"
        p.drawText(w-fm.horizontalAdvance(wl)-m, h-m-fm.descent(), wl)

        # Measurement click points
        p.setPen(QPen(QColor("#00FF88"), 2))
        qi = self._cached_qimage
        if qi and self._click_points:
            dest = self._dest(qi,w,h)
            for pt in self._click_points:
                wx = dest.x() + int(pt[1]/qi.width()*dest.width())
                wy = dest.y() + int(pt[0]/qi.height()*dest.height())
                p.drawEllipse(wx-4, wy-4, 8, 8)

    def _draw_border(self, p, w, h):
        if not self._is_active: return
        pen = QPen(QColor(_COLORS.get(self._plane,"#0078D4")))
        pen.setWidth(2); p.setPen(pen)
        p.drawRect(1,1,w-2,h-2)

    # ── Mouse ─────────────────────────────────────────────────────────────────

    def mousePressEvent(self, e: QMouseEvent):
        if not self._is_active:
            self._is_active = True
            self.became_active.emit(self)
        self._last_mouse = e.position().toPoint()
        self.setFocus(); self.update()

        # Measurement click (Ctrl+Left)
        if (e.button() == Qt.LeftButton and
                e.modifiers() & Qt.ControlModifier and
                self._volume is not None):
            self._handle_measurement_click(e.position().toPoint())

    def mouseMoveEvent(self, e: QMouseEvent):
        pos = e.position().toPoint()
        if self._last_mouse and self._volume is not None:
            d = pos - self._last_mouse
            btns = e.buttons()
            if btns & Qt.LeftButton and not (e.modifiers() & Qt.ControlModifier):
                self._pan += QPointF(d.x(), d.y()); self.update()
            elif btns & Qt.RightButton:
                self._window = max(1., self._window + d.x()*4.)
                self._level  += d.y()*2.
                self._cache_valid = False
                event_bus.emit(WindowLevelChangedEvent(window=self._window, level=self._level))
                self.update()
            elif btns & Qt.MiddleButton:
                self._zoom = max(.1, min(self._zoom*(1+d.y()*.005), 20.)); self.update()

        if self._volume is not None:
            hu = self._hu_at(pos)
            if hu is not None:
                self.pixel_info_changed.emit(
                    f"{self._plane.upper()}  HU:{hu:.0f}  X:{pos.x()}  Y:{pos.y()}")
        self._last_mouse = pos

    def mouseReleaseEvent(self, _): self._last_mouse = None

    def wheelEvent(self, e: QWheelEvent):
        if self._volume is None: return
        if e.modifiers() & Qt.ControlModifier:
            self._zoom = max(.1, min(self._zoom*(1+e.angleDelta().y()*.001), 20.)); self.update()
        else:
            step = 1 if e.angleDelta().y() > 0 else -1
            self.set_slice(self._slice_index - step)
            event_bus.emit(SliceChangedEvent(
                series_uid=self._service.current_series_uid or "",
                plane=self._plane, index=self._slice_index))

    def keyPressEvent(self, e):
        from PySide6.QtGui import QKeyEvent
        if not isinstance(e, QKeyEvent): return
        k = e.key()
        if k in (Qt.Key_Up, Qt.Key_Right):    self.set_slice(self._slice_index+1)
        elif k in (Qt.Key_Down, Qt.Key_Left): self.set_slice(self._slice_index-1)
        elif k in (Qt.Key_Plus, Qt.Key_Equal): self._zoom=min(self._zoom*1.1,20.); self.update()
        elif k == Qt.Key_Minus:                self._zoom=max(self._zoom/1.1,.1);  self.update()
        elif k == Qt.Key_0:                    self._zoom=1.; self._pan=QPointF(0,0); self.update()

    # ── Measurement click handling ────────────────────────────────────────────

    def _handle_measurement_click(self, widget_pos: QPoint) -> None:
        if self._cached_qimage is None: return
        dest = self._dest(self._cached_qimage, self.width(), self.height())
        if not dest.contains(widget_pos): return
        fx = (widget_pos.x()-dest.x())/dest.width()
        fy = (widget_pos.y()-dest.y())/dest.height()
        raw = self._extract()
        row = fy * raw.shape[0]
        col = fx * raw.shape[1]
        self._click_points.append((row, col))
        self.update()
        self._try_compute_measurement(raw)

    def _try_compute_measurement(self, raw: np.ndarray) -> None:
        tool = TOOL_BY_NAME.get(self._active_tool)
        if tool is None: return
        pts = self._click_points
        rs, cs = self._spacing[1], self._spacing[2]

        result: Optional[MeasurementResult] = None
        try:
            if tool.name == "Distance" and len(pts) == 2:
                result = tool.compute(pts[0], pts[1], row_spacing=rs, col_spacing=cs)
                self._click_points.clear()
            elif tool.name == "Angle" and len(pts) == 3:
                result = tool.compute(pts[0], pts[1], pts[2])
                self._click_points.clear()
            elif tool.name in ("Rectangle ROI","Ellipse ROI") and len(pts) == 2:
                result = tool.compute(pts[0], pts[1], image=raw, row_spacing=rs, col_spacing=cs)
                self._click_points.clear()
            elif tool.name == "Circle ROI" and len(pts) == 2:
                result = tool.compute(pts[0], pts[1], image=raw, row_spacing=rs, col_spacing=cs)
                self._click_points.clear()
            elif tool.name == "HU Sampler" and len(pts) == 1:
                result = tool.compute(pts[0], image=raw)
                self._click_points.clear()
        except Exception:
            log.exception("Measurement compute failed")
            self._click_points.clear()

        if result is not None:
            self._mm.add(result)
            log.info("Measurement: {}", result.summary())

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_max(self) -> int:
        if self._volume is None: return 0
        if self._plane == "axial":    return self._volume.shape[0]-1
        elif self._plane == "coronal": return self._volume.shape[1]-1
        else:                          return self._volume.shape[2]-1

    def _hu_at(self, pos: QPoint) -> Optional[float]:
        if self._volume is None or self._cached_qimage is None: return None
        dest = self._dest(self._cached_qimage, self.width(), self.height())
        if not dest.contains(pos): return None
        raw = self._extract()
        r = max(0,min(int((pos.y()-dest.y())/dest.height()*raw.shape[0]),raw.shape[0]-1))
        c = max(0,min(int((pos.x()-dest.x())/dest.width()*raw.shape[1]),raw.shape[1]-1))
        return float(raw[r,c])

    def _on_wl_changed(self, e: WindowLevelChangedEvent):
        if e.window!=self._window or e.level!=self._level:
            self._window=e.window; self._level=e.level
            self._cache_valid=False; self.update()

    def _on_slice_ext(self, e: SliceChangedEvent):
        if e.plane==self._plane: self.set_slice(e.index)
