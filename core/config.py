"""
core/config.py
==============
Application-wide configuration using Pydantic Settings.
All settings can be overridden via environment variables or a .env file.

Design: Single source of truth for runtime configuration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DicomSettings(BaseSettings):
    """DICOM-specific configuration."""

    max_workers: int = Field(default=4, description="Thread pool size for DICOM loading")
    cache_size_mb: int = Field(default=512, description="In-memory slice cache size in MB")
    lazy_load: bool = Field(default=True, description="Enable lazy slice loading")
    auto_sort_slices: bool = Field(default=True, description="Sort slices by ImagePositionPatient")


class RenderingSettings(BaseSettings):
    """Rendering pipeline configuration."""

    use_gpu: bool = Field(default=True, description="Prefer GPU rendering via VTK")
    vtk_multisamples: int = Field(default=4, description="VTK anti-aliasing samples")
    volume_render_quality: Literal["low", "medium", "high"] = Field(
        default="medium", description="Volume rendering quality preset"
    )
    default_interpolation: Literal["nearest", "linear", "cubic"] = Field(
        default="linear", description="Default slice interpolation mode"
    )


class UISettings(BaseSettings):
    """User interface configuration."""

    theme: Literal["dark", "light"] = Field(default="dark", description="Application colour theme")
    font_size: int = Field(default=11, description="Base UI font size in pt")
    show_crosshair: bool = Field(default=True, description="Show MPR crosshair by default")
    show_orientation_labels: bool = Field(
        default=True, description="Show anatomical orientation labels on viewers"
    )
    window_width: int = Field(default=1600, description="Initial window width")
    window_height: int = Field(default=900, description="Initial window height")


class PerformanceSettings(BaseSettings):
    """Performance tuning parameters."""

    max_cpu_workers: int = Field(default=4, description="ProcessPoolExecutor max workers")
    max_thread_workers: int = Field(default=8, description="ThreadPoolExecutor max workers")
    prefetch_slices: int = Field(default=20, description="Number of slices to prefetch ahead")
    numpy_threads: int = Field(default=4, description="NumPy threading limit")


class LoggingSettings(BaseSettings):
    """Logging configuration."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Log level"
    )
    log_to_file: bool = Field(default=True, description="Enable file logging")
    log_dir: Path = Field(
        default=Path.home() / ".medical_viewer" / "logs",
        description="Directory for log files",
    )
    rotation: str = Field(default="10 MB", description="Log file rotation size")
    retention: str = Field(default="7 days", description="Log file retention period")


class AppSettings(BaseSettings):
    """
    Root application settings.

    All nested settings are composed here. Environment variable prefix
    is MV_ (e.g. MV_DICOM__MAX_WORKERS=8).
    """

    model_config = SettingsConfigDict(
        env_prefix="MV_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    app_name: str = Field(default="Medical Viewer", description="Application display name")
    version: str = Field(default="0.1.0", description="Application version string")
    debug: bool = Field(default=False, description="Enable debug mode")

    # Data directories
    data_dir: Path = Field(
        default=Path.home() / ".medical_viewer",
        description="User data directory",
    )
    plugins_dir: Path = Field(
        default=Path.home() / ".medical_viewer" / "plugins",
        description="User plugins directory",
    )

    # Sub-configurations
    dicom: DicomSettings = Field(default_factory=DicomSettings)
    rendering: RenderingSettings = Field(default_factory=RenderingSettings)
    ui: UISettings = Field(default_factory=UISettings)
    performance: PerformanceSettings = Field(default_factory=PerformanceSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    def ensure_directories(self) -> None:
        """Create all required application directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.plugins_dir,
            self.logging.log_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Module-level singleton — import and use anywhere in the codebase
# ---------------------------------------------------------------------------
settings = AppSettings()
