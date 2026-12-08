"""
rendering/transfer_functions.py
================================
Transfer function presets for VTK volume rendering.

A transfer function maps Hounsfield Unit values to:
  * Opacity (scalar opacity transfer function)
  * Colour  (colour transfer function — RGB)

Each preset is tailored to highlight a specific tissue type.

Design
------
* OpacityPoint  — (hu, opacity) pair
* ColorPoint    — (hu, r, g, b) triple
* TransferFunctionPreset — named collection of points
* PRESETS dict  — all built-in presets indexed by name

All values are in the standard HU range (-1024 … 3071).
Opacity values are in [0.0, 1.0].
Colour values are in [0.0, 1.0] (VTK convention).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class OpacityPoint:
    """Single control point for the scalar opacity transfer function."""
    hu: float
    opacity: float


@dataclass(frozen=True)
class ColorPoint:
    """Single control point for the colour transfer function."""
    hu: float
    r: float
    g: float
    b: float


@dataclass
class TransferFunctionPreset:
    """Named transfer function preset for VTK volume rendering."""

    name: str
    opacity_points: list[OpacityPoint] = field(default_factory=list)
    color_points: list[ColorPoint] = field(default_factory=list)
    description: str = ""

    # Scalar range to map into the VTK pipeline
    scalar_range: tuple[float, float] = (-1024.0, 3072.0)

    # Rendering quality hint
    shade: bool = True
    ambient: float = 0.1
    diffuse: float = 0.9
    specular: float = 0.2
    specular_power: float = 10.0


# ============================================================================
# Built-in presets
# ============================================================================

_CT_BONE = TransferFunctionPreset(
    name="CT Bone",
    description="Emphasises cortical bone; soft tissue semi-transparent.",
    opacity_points=[
        OpacityPoint(-1024, 0.00),
        OpacityPoint( -800, 0.00),
        OpacityPoint(  -50, 0.05),
        OpacityPoint(  150, 0.00),
        OpacityPoint(  350, 0.15),
        OpacityPoint(  700, 0.85),
        OpacityPoint( 3071, 0.85),
    ],
    color_points=[
        ColorPoint(-1024, 0.00, 0.00, 0.00),
        ColorPoint( -800, 0.00, 0.00, 0.00),
        ColorPoint(  -50, 0.50, 0.30, 0.15),
        ColorPoint(  150, 0.75, 0.60, 0.40),
        ColorPoint(  350, 0.85, 0.75, 0.55),
        ColorPoint(  700, 1.00, 0.95, 0.85),
        ColorPoint( 3071, 1.00, 1.00, 1.00),
    ],
    shade=True,
    specular=0.3,
    specular_power=15.0,
)

_CT_SOFT_TISSUE = TransferFunctionPreset(
    name="CT Soft Tissue",
    description="Renders soft tissue with skin and muscle visible.",
    opacity_points=[
        OpacityPoint(-1024, 0.00),
        OpacityPoint( -600, 0.00),
        OpacityPoint(  -50, 0.00),
        OpacityPoint(   20, 0.15),
        OpacityPoint(  100, 0.30),
        OpacityPoint(  300, 0.15),
        OpacityPoint(  700, 0.00),
        OpacityPoint( 3071, 0.00),
    ],
    color_points=[
        ColorPoint(-1024, 0.00, 0.00, 0.00),
        ColorPoint( -600, 0.00, 0.00, 0.00),
        ColorPoint(  -50, 0.62, 0.36, 0.18),
        ColorPoint(   20, 0.88, 0.60, 0.45),
        ColorPoint(  100, 0.95, 0.72, 0.58),
        ColorPoint(  300, 0.85, 0.65, 0.50),
        ColorPoint( 3071, 1.00, 1.00, 1.00),
    ],
    shade=True,
    ambient=0.2,
    diffuse=0.8,
)

_CT_MIP = TransferFunctionPreset(
    name="MIP",
    description="Maximum Intensity Projection — all dense structures visible.",
    opacity_points=[
        OpacityPoint(-1024, 0.00),
        OpacityPoint( -800, 0.00),
        OpacityPoint(  300, 0.80),
        OpacityPoint( 3071, 1.00),
    ],
    color_points=[
        ColorPoint(-1024, 0.00, 0.00, 0.00),
        ColorPoint( -800, 0.00, 0.00, 0.00),
        ColorPoint(  300, 1.00, 1.00, 1.00),
        ColorPoint( 3071, 1.00, 1.00, 1.00),
    ],
    shade=False,
    ambient=1.0,
    diffuse=0.0,
    specular=0.0,
)

_CT_LUNG = TransferFunctionPreset(
    name="CT Lung",
    description="Shows lung parenchyma and vasculature.",
    opacity_points=[
        OpacityPoint(-1024, 0.00),
        OpacityPoint( -900, 0.00),
        OpacityPoint( -500, 0.20),
        OpacityPoint( -100, 0.10),
        OpacityPoint(  100, 0.00),
        OpacityPoint( 3071, 0.00),
    ],
    color_points=[
        ColorPoint(-1024, 0.00, 0.00, 0.00),
        ColorPoint( -900, 0.05, 0.05, 0.20),
        ColorPoint( -500, 0.20, 0.40, 0.70),
        ColorPoint( -100, 0.60, 0.70, 0.80),
        ColorPoint(  100, 0.80, 0.80, 0.80),
        ColorPoint( 3071, 1.00, 1.00, 1.00),
    ],
    shade=True,
)

_CT_ANGIO = TransferFunctionPreset(
    name="CT Angio",
    description="CT angiography — highlights contrast-enhanced vessels.",
    opacity_points=[
        OpacityPoint(-1024, 0.00),
        OpacityPoint( -600, 0.00),
        OpacityPoint(  100, 0.00),
        OpacityPoint(  200, 0.70),
        OpacityPoint(  500, 0.85),
        OpacityPoint( 1000, 0.90),
        OpacityPoint( 3071, 0.90),
    ],
    color_points=[
        ColorPoint(-1024, 0.00, 0.00, 0.00),
        ColorPoint(  100, 0.00, 0.00, 0.00),
        ColorPoint(  200, 0.95, 0.10, 0.10),
        ColorPoint(  500, 1.00, 0.50, 0.20),
        ColorPoint( 3071, 1.00, 1.00, 1.00),
    ],
    shade=True,
    specular=0.4,
    specular_power=20.0,
)

_CT_BRAIN = TransferFunctionPreset(
    name="CT Brain",
    description="Brain parenchyma and grey/white matter contrast.",
    opacity_points=[
        OpacityPoint(-1024, 0.00),
        OpacityPoint(  -50, 0.00),
        OpacityPoint(   10, 0.10),
        OpacityPoint(   45, 0.50),
        OpacityPoint(   80, 0.30),
        OpacityPoint(  200, 0.00),
        OpacityPoint( 3071, 0.00),
    ],
    color_points=[
        ColorPoint(-1024, 0.00, 0.00, 0.00),
        ColorPoint(  -50, 0.00, 0.00, 0.00),
        ColorPoint(   10, 0.30, 0.20, 0.10),
        ColorPoint(   45, 0.75, 0.65, 0.55),
        ColorPoint(   80, 0.90, 0.80, 0.70),
        ColorPoint(  200, 1.00, 0.95, 0.85),
        ColorPoint( 3071, 1.00, 1.00, 1.00),
    ],
    shade=True,
    ambient=0.3,
)

# ── Public registry ──────────────────────────────────────────────────────────

PRESETS: dict[str, TransferFunctionPreset] = {
    p.name: p for p in [
        _CT_BONE,
        _CT_SOFT_TISSUE,
        _CT_MIP,
        _CT_LUNG,
        _CT_ANGIO,
        _CT_BRAIN,
    ]
}

DEFAULT_PRESET_NAME = "CT Bone"


def get_preset(name: str) -> TransferFunctionPreset:
    """Return the preset named *name*, or the default if not found."""
    return PRESETS.get(name, PRESETS[DEFAULT_PRESET_NAME])


def preset_names() -> list[str]:
    """Return all preset names in display order."""
    return list(PRESETS.keys())
