"""
models/window_presets.py
========================
Window / Level (Brightness / Contrast) presets for common CT tissue types.

Values are expressed in Hounsfield Units (HU):
    Window Width  = total HU range displayed
    Window Level  = centre of the displayed HU range

Reference: standard radiological conventions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WindowPreset:
    """A single named window/level preset."""

    name: str
    window: float   # HU width
    level: float    # HU centre
    description: str = ""


# ---------------------------------------------------------------------------
# Built-in presets
# ---------------------------------------------------------------------------

WINDOW_PRESETS: list[WindowPreset] = [
    WindowPreset("Abdomen",      window=400,  level=40,    description="Soft tissue of abdomen"),
    WindowPreset("Angio",        window=600,  level=300,   description="CT angiography"),
    WindowPreset("Bone",         window=1500, level=400,   description="Cortical bone detail"),
    WindowPreset("Brain",        window=80,   level=40,    description="Brain parenchyma"),
    WindowPreset("Brain Stroke", window=30,   level=30,    description="Subtle ischaemic changes"),
    WindowPreset("Chest",        window=1500, level=-600,  description="Lung parenchyma"),
    WindowPreset("Colon",        window=1500, level=-100,  description="CT colonography"),
    WindowPreset("Larynx",       window=180,  level=80,    description="Larynx soft tissue"),
    WindowPreset("Liver",        window=150,  level=70,    description="Hepatic parenchyma"),
    WindowPreset("Lung",         window=1500, level=-600,  description="Lung window"),
    WindowPreset("Mediastinum",  window=350,  level=50,    description="Mediastinal structures"),
    WindowPreset("Pelvis",       window=400,  level=40,    description="Pelvic soft tissue"),
    WindowPreset("Soft Tissue",  window=400,  level=40,    description="General soft tissue"),
    WindowPreset("Spine",        window=400,  level=40,    description="Spinal canal and cord"),
    WindowPreset("Subdural",     window=200,  level=75,    description="Subdural haemorrhage"),
    WindowPreset("Temporal",     window=2800, level=600,   description="Temporal bone / IAC"),
]

# Convenience lookup by name
PRESET_BY_NAME: dict[str, WindowPreset] = {p.name: p for p in WINDOW_PRESETS}


def get_preset(name: str) -> WindowPreset | None:
    """Return the preset with the given *name*, or None if not found."""
    return PRESET_BY_NAME.get(name)


def get_preset_names() -> list[str]:
    """Return all preset names in display order."""
    return [p.name for p in WINDOW_PRESETS]
