"""
rendering/surface_extractor.py
================================
Phase 12 — Marching Cubes iso-surface extraction using VTK.

Pipeline
--------
  vtkImageData (float32 HU)
       │
  vtkMarchingCubes / vtkFlyingEdges3D  ← iso-value (HU threshold)
       │
  vtkPolyDataNormals                   ← smooth normals for lighting
       │
  vtkWindowedSincPolyDataFilter        ← optional mesh smoothing
       │
  vtkPolyData  ────────────────────────→ export as STL / OBJ
       │
  vtkPolyDataMapper → vtkActor         → rendered in VolumeViewport

Algorithms
----------
* vtkFlyingEdges3D   — fast multi-threaded marching cubes (preferred)
* vtkMarchingCubes   — classic; used as fallback if FlyingEdges unavailable

Export
------
* STL  via vtkSTLWriter
* OBJ  via vtkOBJWriter (optional)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

try:
    import vtk
    from vtk.util import numpy_support as vtk_np
    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False

from core.exceptions import RenderingError
from core.logger import get_logger

log = get_logger(__name__)


class SurfaceExtractor:
    """
    Extracts an iso-surface from a 3-D HU volume using Marching Cubes.

    Parameters
    ----------
    use_flying_edges : bool
        Use the faster FlyingEdges3D algorithm (VTK ≥ 8.2).
        Falls back to MarchingCubes if unavailable.
    """

    def __init__(self, use_flying_edges: bool = True) -> None:
        if not VTK_AVAILABLE:
            raise RenderingError("VTK is not installed. Run: pip install vtk")
        self._use_flying_edges = use_flying_edges and hasattr(vtk, "vtkFlyingEdges3D")
        self._poly_data: Optional["vtk.vtkPolyData"] = None
        log.info(
            "SurfaceExtractor initialised (algorithm={})",
            "FlyingEdges3D" if self._use_flying_edges else "MarchingCubes",
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def extract(
        self,
        volume: np.ndarray,
        iso_value: float,
        spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        smooth_iterations: int = 15,
        smooth_pass_band: float = 0.001,
        compute_normals: bool = True,
    ) -> "vtk.vtkPolyData":
        """
        Run Marching Cubes on *volume* at *iso_value*.

        Parameters
        ----------
        volume           : 3-D float32 HU array (slices, rows, cols).
        iso_value        : HU threshold defining the surface.
        spacing          : (dz, dy, dx) voxel spacing in mm.
        smooth_iterations: Windowed-sinc smoothing passes (0 = disabled).
        smooth_pass_band : Pass-band for the windowed-sinc filter (lower = smoother).
        compute_normals  : Compute smooth surface normals for Phong shading.

        Returns
        -------
        vtkPolyData — the extracted mesh.
        """
        if volume.ndim != 3:
            raise RenderingError(f"Volume must be 3-D, got shape {volume.shape}")

        n_slices, n_rows, n_cols = volume.shape
        log.info(
            "Extracting iso-surface: shape={} iso={:.0f} HU spacing={}",
            volume.shape, iso_value, spacing,
        )

        # ── Build vtkImageData ────────────────────────────────────────────────
        flat = np.ascontiguousarray(volume.ravel(order="C"), dtype=np.float32)
        vtk_array = vtk_np.numpy_to_vtk(flat, deep=True, array_type=vtk.VTK_FLOAT)

        image_data = vtk.vtkImageData()
        image_data.SetDimensions(n_cols, n_rows, n_slices)
        image_data.SetSpacing(spacing[2], spacing[1], spacing[0])
        image_data.SetOrigin(0.0, 0.0, 0.0)
        image_data.GetPointData().SetScalars(vtk_array)

        # ── Marching Cubes ────────────────────────────────────────────────────
        if self._use_flying_edges:
            mc = vtk.vtkFlyingEdges3D()
        else:
            mc = vtk.vtkMarchingCubes()

        mc.SetInputData(image_data)
        mc.SetValue(0, iso_value)
        mc.ComputeNormalsOff()   # we add normals after smoothing
        mc.ComputeGradientsOff()
        mc.Update()

        poly = mc.GetOutput()
        n_polys = poly.GetNumberOfCells()
        log.info("Marching Cubes: {:,} triangles", n_polys)

        if n_polys == 0:
            log.warning(
                "No surface generated at iso_value={:.0f}. "
                "Try adjusting the HU threshold.", iso_value
            )
            self._poly_data = poly
            return poly

        # ── Smoothing ─────────────────────────────────────────────────────────
        if smooth_iterations > 0:
            smoother = vtk.vtkWindowedSincPolyDataFilter()
            smoother.SetInputData(poly)
            smoother.SetNumberOfIterations(smooth_iterations)
            smoother.SetPassBand(smooth_pass_band)
            smoother.BoundarySmoothingOff()
            smoother.FeatureEdgeSmoothingOff()
            smoother.NonManifoldSmoothingOn()
            smoother.NormalizeCoordinatesOn()
            smoother.Update()
            poly = smoother.GetOutput()

        # ── Normals ───────────────────────────────────────────────────────────
        if compute_normals:
            normals = vtk.vtkPolyDataNormals()
            normals.SetInputData(poly)
            normals.SetFeatureAngle(60.0)
            normals.SplittingOff()
            normals.Update()
            poly = normals.GetOutput()

        self._poly_data = poly
        log.info(
            "Surface ready: {:,} triangles  {:,} points",
            poly.GetNumberOfCells(),
            poly.GetNumberOfPoints(),
        )
        return poly

    @property
    def poly_data(self) -> Optional["vtk.vtkPolyData"]:
        """The most recently extracted vtkPolyData, or None."""
        return self._poly_data

    def get_surface_stats(self) -> dict[str, float | int]:
        """Return basic mesh statistics for the last extraction."""
        if self._poly_data is None:
            return {}
        mass = vtk.vtkMassProperties()
        mass.SetInputData(self._poly_data)
        mass.Update()
        return {
            "triangles": int(self._poly_data.GetNumberOfCells()),
            "points": int(self._poly_data.GetNumberOfPoints()),
            "volume_mm3": round(abs(float(mass.GetVolume())), 2),
            "surface_area_mm2": round(float(mass.GetSurfaceArea()), 2),
        }

    # ── Export ────────────────────────────────────────────────────────────────

    def export_stl(self, path: Path, binary: bool = True) -> None:
        """
        Write the extracted surface to an STL file.

        Parameters
        ----------
        path   : Destination file path (extension .stl recommended).
        binary : True = binary STL (smaller); False = ASCII STL.
        """
        if self._poly_data is None:
            raise RenderingError("No surface extracted. Call extract() first.")

        writer = vtk.vtkSTLWriter()
        writer.SetFileName(str(path))
        writer.SetInputData(self._poly_data)
        if binary:
            writer.SetFileTypeToBinary()
        else:
            writer.SetFileTypeToASCII()
        writer.Write()
        log.info("STL exported to: {}", path)

    def export_obj(self, path: Path) -> None:
        """Write the extracted surface to a Wavefront OBJ file."""
        if self._poly_data is None:
            raise RenderingError("No surface extracted. Call extract() first.")

        writer = vtk.vtkOBJWriter()
        writer.SetFileName(str(path))
        writer.SetInputData(self._poly_data)
        writer.Write()
        log.info("OBJ exported to: {}", path)

    # ── VTK actor (for rendering in VolumeViewport) ───────────────────────────

    def build_actor(
        self,
        color: tuple[float, float, float] = (0.9, 0.85, 0.75),
        opacity: float = 1.0,
        specular: float = 0.3,
    ) -> "vtk.vtkActor":
        """
        Wrap the extracted surface as a vtkActor ready to add to a renderer.

        Parameters
        ----------
        color   : (r, g, b) surface diffuse colour in [0,1].
        opacity : Surface opacity (1.0 = fully opaque).
        specular: Specular reflectance coefficient.

        Returns
        -------
        vtkActor
        """
        if self._poly_data is None:
            raise RenderingError("No surface extracted. Call extract() first.")

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(self._poly_data)
        mapper.ScalarVisibilityOff()

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*color)
        prop.SetOpacity(opacity)
        prop.SetSpecular(specular)
        prop.SetSpecularPower(20.0)
        prop.SetInterpolationToPhong()

        return actor
