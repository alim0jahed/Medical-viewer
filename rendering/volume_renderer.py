"""
rendering/volume_renderer.py
=============================
VTK-based GPU volume renderer implementing IVolumeRenderer.

Architecture
------------
                     NumPy float32 volume
                           │
                    VtkFloatArray → vtkImageData
                           │
                  vtkGPUVolumeRayCastMapper   (GPU ray casting)
                           │
              vtkVolume  ← vtkVolumeProperty
                           │
                      vtkRenderer
                           │
               vtkGenericOpenGLRenderWindow  ← embedded in Qt widget

Interaction
-----------
vtkRenderWindowInteractor with vtkInteractorStyleTrackballCamera provides:
  * Rotate  — left-drag
  * Pan     — middle-drag or Shift+left-drag
  * Zoom    — scroll wheel or right-drag
  * Reset   — 'r' key

Clipping planes
---------------
Six interactive clipping planes (one per axis face) are managed by the
VolumeRenderer and exposed via set_clip_plane().

Thread safety
-------------
All VTK calls must happen on the Qt main thread.  The VolumeRenderer object
itself is created on the main thread by VolumeViewport (the Qt widget).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import vtk
    from vtk.util import numpy_support as vtk_np
    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False

from core.exceptions import RenderingError, VolumeNotLoadedError
from core.interfaces import IVolumeRenderer
from core.logger import get_logger
from rendering.transfer_functions import TransferFunctionPreset, get_preset

log = get_logger(__name__)


class VolumeRenderer(IVolumeRenderer):
    """
    GPU volume renderer using VTK's ray-casting mapper.

    Parameters
    ----------
    render_window : vtk.vtkRenderWindow
        The VTK window to render into (provided by VolumeViewport).
    """

    def __init__(self, render_window: "vtk.vtkRenderWindow") -> None:
        if not VTK_AVAILABLE:
            raise RenderingError("VTK is not installed. Run: pip install vtk")

        self._render_window = render_window
        self._renderer: Optional["vtk.vtkRenderer"] = None
        self._volume_actor: Optional["vtk.vtkVolume"] = None
        self._mapper: Optional["vtk.vtkGPUVolumeRayCastMapper"] = None
        self._image_data: Optional["vtk.vtkImageData"] = None
        self._volume_property: Optional["vtk.vtkVolumeProperty"] = None
        self._spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._current_preset_name: str = "CT Bone"
        self._clip_planes: "vtk.vtkPlaneCollection" = vtk.vtkPlaneCollection()

        self._setup_renderer()
        log.info("VolumeRenderer initialised (VTK {})", vtk.vtkVersion().GetVTKVersion())

    # ── IVolumeRenderer ──────────────────────────────────────────────────────

    def set_volume(
        self,
        volume: np.ndarray,
        spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        """
        Upload a 3-D float32 HU volume to the VTK pipeline.

        Parameters
        ----------
        volume  : np.ndarray — shape (slices, rows, cols), dtype float32.
        spacing : (dz, dy, dx) voxel spacing in mm.
        """
        if volume.ndim != 3:
            raise RenderingError(f"Volume must be 3-D, got shape {volume.shape}")

        self._spacing = spacing
        n_slices, n_rows, n_cols = volume.shape

        # ── Convert numpy → vtkImageData ────────────────────────────────────
        flat = np.ascontiguousarray(volume.ravel(order="C"), dtype=np.float32)
        vtk_array = vtk_np.numpy_to_vtk(flat, deep=True, array_type=vtk.VTK_FLOAT)
        vtk_array.SetName("HU")

        image_data = vtk.vtkImageData()
        # VTK uses (x=cols, y=rows, z=slices) ordering
        image_data.SetDimensions(n_cols, n_rows, n_slices)
        image_data.SetSpacing(spacing[2], spacing[1], spacing[0])  # dx, dy, dz
        image_data.SetOrigin(0.0, 0.0, 0.0)
        image_data.GetPointData().SetScalars(vtk_array)

        self._image_data = image_data

        # Rebuild mapper and actor
        self._build_pipeline()
        self._apply_preset(get_preset(self._current_preset_name))
        self.reset_camera()
        self.render()

        log.info(
            "Volume uploaded: shape={} spacing={:.2f}×{:.2f}×{:.2f} mm",
            volume.shape, *spacing,
        )

    def set_transfer_function(
        self,
        opacity_points: list[tuple[float, float]],
        color_points: list[tuple[float, float, float, float, float]],
    ) -> None:
        """
        Set custom transfer functions from point lists.

        Parameters
        ----------
        opacity_points : list of (hu, opacity) pairs.
        color_points   : list of (hu, r, g, b) tuples (values in [0,1]).
        """
        if self._volume_property is None:
            raise VolumeNotLoadedError()

        otf = vtk.vtkPiecewiseFunction()
        for hu, op in opacity_points:
            otf.AddPoint(hu, op)

        ctf = vtk.vtkColorTransferFunction()
        for hu, r, g, b in color_points:
            ctf.AddRGBPoint(hu, r, g, b)

        self._volume_property.SetScalarOpacity(otf)
        self._volume_property.SetColor(ctf)
        self.render()

    def render(self) -> None:
        """Trigger a VTK render pass."""
        self._render_window.Render()

    # ── Preset API ────────────────────────────────────────────────────────────

    def apply_preset_by_name(self, name: str) -> None:
        """Switch to the named transfer function preset."""
        preset = get_preset(name)
        self._current_preset_name = preset.name
        if self._volume_property is not None:
            self._apply_preset(preset)
            self.render()
            log.debug("Applied preset: {}", name)

    # ── Camera ────────────────────────────────────────────────────────────────

    def reset_camera(self) -> None:
        """Fit the camera to the loaded volume."""
        if self._renderer:
            self._renderer.ResetCamera()

    def set_camera_position(
        self,
        position: tuple[float, float, float],
        focal_point: tuple[float, float, float],
        view_up: tuple[float, float, float],
    ) -> None:
        if self._renderer is None:
            return
        cam = self._renderer.GetActiveCamera()
        cam.SetPosition(*position)
        cam.SetFocalPoint(*focal_point)
        cam.SetViewUp(*view_up)
        self._renderer.ResetCameraClippingRange()

    # ── Clipping planes ───────────────────────────────────────────────────────

    def set_clip_plane(
        self,
        axis: int,           # 0=X, 1=Y, 2=Z
        face: int,           # 0=min face, 1=max face
        fraction: float,     # 0.0–1.0 position along the axis
    ) -> None:
        """
        Set a clipping plane along *axis* at *fraction* of the volume extent.

        Parameters
        ----------
        axis     : 0 (X/cols), 1 (Y/rows), 2 (Z/slices).
        face     : 0 = near face (normal points inward), 1 = far face.
        fraction : 0.0 = at origin, 1.0 = at far edge.
        """
        if self._image_data is None or self._mapper is None:
            return

        bounds = self._image_data.GetBounds()
        # bounds = (xmin, xmax, ymin, ymax, zmin, zmax)
        axis_min = bounds[axis * 2]
        axis_max = bounds[axis * 2 + 1]
        pos = axis_min + fraction * (axis_max - axis_min)

        normal = [0.0, 0.0, 0.0]
        normal[axis] = 1.0 if face == 0 else -1.0

        plane = vtk.vtkPlane()
        origin = [0.0, 0.0, 0.0]
        origin[axis] = pos
        plane.SetOrigin(*origin)
        plane.SetNormal(*normal)

        idx = axis * 2 + face
        if self._mapper.GetClippingPlanes() is None:
            self._mapper.SetClippingPlanes(self._clip_planes)

        # Replace or add the plane at the expected index
        while self._clip_planes.GetNumberOfItems() <= idx:
            self._clip_planes.AddItem(vtk.vtkPlane())
        self._clip_planes.ReplaceItem(idx, plane)
        self.render()

    def clear_clip_planes(self) -> None:
        """Remove all clipping planes."""
        self._clip_planes.RemoveAllItems()
        if self._mapper:
            self._mapper.RemoveAllClippingPlanes()
        self.render()

    # ── Background ────────────────────────────────────────────────────────────

    def set_background_color(self, r: float, g: float, b: float) -> None:
        if self._renderer:
            self._renderer.SetBackground(r, g, b)
            self.render()

    # ── Private ───────────────────────────────────────────────────────────────

    def _setup_renderer(self) -> None:
        """Create and add the vtkRenderer to the render window."""
        self._renderer = vtk.vtkRenderer()
        self._renderer.SetBackground(0.1, 0.1, 0.1)
        self._render_window.AddRenderer(self._renderer)

    def _build_pipeline(self) -> None:
        """
        Construct mapper → volume_property → volume_actor → renderer.
        Removes any previous volume actor first.
        """
        if self._volume_actor and self._renderer:
            self._renderer.RemoveVolume(self._volume_actor)

        # ── Mapper ───────────────────────────────────────────────────────────
        mapper = vtk.vtkGPUVolumeRayCastMapper()
        mapper.SetInputData(self._image_data)
        mapper.SetBlendModeToComposite()
        # AutoAdjustSampleDistances degrades quality on large volumes; disable
        mapper.AutoAdjustSampleDistancesOff()
        mapper.SetSampleDistance(0.5)
        mapper.SetClippingPlanes(self._clip_planes)

        # ── Volume property ──────────────────────────────────────────────────
        prop = vtk.vtkVolumeProperty()
        prop.ShadeOn()
        prop.SetInterpolationTypeToLinear()
        prop.SetAmbient(0.1)
        prop.SetDiffuse(0.9)
        prop.SetSpecular(0.2)
        prop.SetSpecularPower(10.0)

        # ── Volume actor ─────────────────────────────────────────────────────
        actor = vtk.vtkVolume()
        actor.SetMapper(mapper)
        actor.SetProperty(prop)

        self._renderer.AddVolume(actor)

        self._mapper = mapper
        self._volume_property = prop
        self._volume_actor = actor

    def _apply_preset(self, preset: TransferFunctionPreset) -> None:
        """Write preset transfer functions into the current volume property."""
        if self._volume_property is None:
            return

        # Opacity transfer function
        otf = vtk.vtkPiecewiseFunction()
        for pt in preset.opacity_points:
            otf.AddPoint(pt.hu, pt.opacity)

        # Colour transfer function
        ctf = vtk.vtkColorTransferFunction()
        for pt in preset.color_points:
            ctf.AddRGBPoint(pt.hu, pt.r, pt.g, pt.b)

        self._volume_property.SetScalarOpacity(otf)
        self._volume_property.SetColor(ctf)

        if preset.shade:
            self._volume_property.ShadeOn()
        else:
            self._volume_property.ShadeOff()

        self._volume_property.SetAmbient(preset.ambient)
        self._volume_property.SetDiffuse(preset.diffuse)
        self._volume_property.SetSpecular(preset.specular)
        self._volume_property.SetSpecularPower(preset.specular_power)
