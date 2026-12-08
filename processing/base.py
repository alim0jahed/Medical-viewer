"""
processing/base.py
==================
Base classes for the image processing framework.

Design
------
* ImageFilter  — stateless, thread-safe unit of work.
* ProcessingPipeline — ordered chain of filters; can be serialised to JSON
  for saving/loading processing sessions.
* FilterRegistry — maps string names to filter classes; used by the UI
  toolbox and by the plugin system to discover filters at runtime.

All filters receive and return 2-D float32 arrays.
The pipeline runs each step in sequence; exceptions in one step are caught,
logged, and raised as PipelineError so the caller can show an error dialog.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Type

import numpy as np

from core.exceptions import FilterError, PipelineError
from core.interfaces import IImageFilter, IProcessingPipeline
from core.logger import get_logger

log = get_logger(__name__)


# ============================================================================
# Parameter descriptor
# ============================================================================

@dataclass
class FilterParam:
    """Describes one configurable parameter of a filter."""

    name: str
    label: str
    type: str               # "int" | "float" | "bool" | "choice"
    default: Any
    minimum: Any = None
    maximum: Any = None
    step: Any = None
    choices: list[str] = field(default_factory=list)
    tooltip: str = ""

    def validate(self, value: Any) -> Any:
        """Clamp or coerce *value* to the valid range for this parameter."""
        if self.type == "int":
            v = int(value)
            if self.minimum is not None:
                v = max(self.minimum, v)
            if self.maximum is not None:
                v = min(self.maximum, v)
            return v
        if self.type == "float":
            v = float(value)
            if self.minimum is not None:
                v = max(float(self.minimum), v)
            if self.maximum is not None:
                v = min(float(self.maximum), v)
            return v
        if self.type == "bool":
            return bool(value)
        if self.type == "choice":
            return value if value in self.choices else self.default
        return value


# ============================================================================
# Base filter
# ============================================================================

class ImageFilter(IImageFilter, ABC):
    """
    Abstract base for all image filters.

    Subclasses must implement:
        name        (property)
        category    (property)
        params      (property) → list[FilterParam]
        _apply()    → np.ndarray
    """

    @property
    @abstractmethod
    def params(self) -> list[FilterParam]:
        """Ordered list of configurable parameters for this filter."""

    @property
    def category(self) -> str:
        return "General"

    def apply(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        """
        Validate params, run _apply(), and ensure output dtype is float32.

        Parameters
        ----------
        image : np.ndarray
            2-D float32 input slice.
        **kwargs :
            Parameter values; missing keys fall back to param defaults.
        """
        if image.ndim != 2:
            raise FilterError(self.name, f"Expected 2-D array, got shape {image.shape}")

        # Merge defaults with supplied values and validate
        resolved: dict[str, Any] = {}
        for p in self.params:
            val = kwargs.get(p.name, p.default)
            resolved[p.name] = p.validate(val)

        t0 = time.perf_counter()
        try:
            result = self._apply(image.astype(np.float32), **resolved)
        except Exception as exc:
            raise FilterError(self.name, str(exc)) from exc

        elapsed = (time.perf_counter() - t0) * 1000
        log.debug("Filter '{}' applied in {:.1f} ms", self.name, elapsed)

        if result.ndim != 2:
            raise FilterError(self.name, f"Filter returned non-2D array: {result.shape}")

        return result.astype(np.float32)

    @abstractmethod
    def _apply(self, image: np.ndarray, **params: Any) -> np.ndarray:
        """Perform the actual filter operation. Input is guaranteed float32."""


# ============================================================================
# Pipeline step
# ============================================================================

@dataclass
class PipelineStep:
    """One step in a ProcessingPipeline."""

    filter_instance: ImageFilter
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "filter": self.filter_instance.name,
            "params": self.params,
            "enabled": self.enabled,
        }


# ============================================================================
# Pipeline
# ============================================================================

class ProcessingPipeline(IProcessingPipeline):
    """
    Ordered, serialisable chain of ImageFilter steps.

    Parameters
    ----------
    name : str
        Human-readable pipeline name (used for save/load).
    """

    def __init__(self, name: str = "Default") -> None:
        self.name = name
        self._steps: list[PipelineStep] = []

    # ── IProcessingPipeline ──────────────────────────────────────────────────

    def add_step(self, filter_: IImageFilter, **params: Any) -> None:
        if not isinstance(filter_, ImageFilter):
            raise TypeError(f"Expected ImageFilter, got {type(filter_).__name__}")
        self._steps.append(PipelineStep(filter_instance=filter_, params=params))
        log.debug("Pipeline '{}': added step '{}'", self.name, filter_.name)

    def remove_step(self, index: int) -> None:
        if 0 <= index < len(self._steps):
            removed = self._steps.pop(index)
            log.debug("Pipeline '{}': removed step '{}'", self.name, removed.filter_instance.name)
        else:
            raise IndexError(f"Pipeline step index {index} out of range")

    def run(self, image: np.ndarray) -> np.ndarray:
        """
        Execute all enabled steps in order.

        Raises PipelineError on the first failing step.
        """
        result = image.astype(np.float32)
        for idx, step in enumerate(self._steps):
            if not step.enabled:
                continue
            try:
                result = step.filter_instance.apply(result, **step.params)
            except FilterError as exc:
                raise PipelineError(idx, step.filter_instance.name, str(exc)) from exc
        return result

    def clear(self) -> None:
        self._steps.clear()

    # ── Extras ───────────────────────────────────────────────────────────────

    @property
    def steps(self) -> list[PipelineStep]:
        return list(self._steps)

    def __len__(self) -> int:
        return len(self._steps)

    def to_json(self) -> str:
        data = {
            "name": self.name,
            "steps": [s.to_dict() for s in self._steps],
        }
        return json.dumps(data, indent=2)


# ============================================================================
# Filter registry
# ============================================================================

class FilterRegistry:
    """
    Global registry mapping filter names to filter classes.

    Filters register themselves via @FilterRegistry.register or are added
    explicitly by calling FilterRegistry.register_class().
    """

    _registry: dict[str, Type[ImageFilter]] = {}

    @classmethod
    def register(cls, filter_class: Type[ImageFilter]) -> Type[ImageFilter]:
        """Class decorator — add *filter_class* to the registry."""
        cls._registry[filter_class(  # type: ignore[call-arg]
        ).name if not hasattr(filter_class, '_name') else filter_class._name] = filter_class
        # Re-instantiate to get the name safely
        instance = filter_class()
        cls._registry[instance.name] = filter_class
        log.debug("Registered filter: '{}'", instance.name)
        return filter_class

    @classmethod
    def register_class(cls, filter_class: Type[ImageFilter]) -> None:
        """Programmatically register a filter class."""
        instance = filter_class()
        cls._registry[instance.name] = filter_class

    @classmethod
    def get(cls, name: str) -> Optional[Type[ImageFilter]]:
        """Return the filter class for *name*, or None."""
        return cls._registry.get(name)

    @classmethod
    def create(cls, name: str) -> Optional[ImageFilter]:
        """Instantiate a filter by name, or return None if not found."""
        klass = cls._registry.get(name)
        return klass() if klass else None

    @classmethod
    def all_names(cls) -> list[str]:
        """All registered filter names."""
        return sorted(cls._registry.keys())

    @classmethod
    def by_category(cls) -> dict[str, list[str]]:
        """Return a dict mapping category → sorted list of filter names."""
        result: dict[str, list[str]] = {}
        for name, klass in cls._registry.items():
            cat = klass().category
            result.setdefault(cat, []).append(name)
        for cat in result:
            result[cat].sort()
        return result
