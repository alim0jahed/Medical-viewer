"""
core/events.py
==============
Application-wide event bus implementing the Observer pattern.

Design decisions
----------------
* Decouples modules — senders do not know about receivers.
* Thread-safe subscription and emission via a lock.
* Typed event payloads via dataclasses for static analysis.
* Qt signals are preferred inside a single widget tree; this bus handles
  cross-module communication that spans non-Qt boundaries (e.g. service →
  processing worker → UI panel).

Usage
-----
    # Subscribe
    from core.events import event_bus, SliceChangedEvent
    event_bus.subscribe(SliceChangedEvent, my_handler)

    # Emit
    event_bus.emit(SliceChangedEvent(series_uid="1.2.3", index=42))
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Type, TypeVar

from core.logger import get_logger

log = get_logger(__name__)

# ── Type variable for event payloads ────────────────────────────────────────
E = TypeVar("E", bound="BaseEvent")
Handler = Callable[[Any], None]


# ============================================================================
# Base event
# ============================================================================

@dataclass
class BaseEvent:
    """All application events inherit from this class."""
    pass


# ============================================================================
# DICOM / Study events
# ============================================================================

@dataclass
class StudyLoadStartedEvent(BaseEvent):
    """Emitted when a DICOM study begins loading."""
    path: str
    estimated_files: int = 0


@dataclass
class StudyLoadProgressEvent(BaseEvent):
    """Emitted periodically during DICOM loading."""
    path: str
    loaded: int
    total: int

    @property
    def percent(self) -> float:
        return (self.loaded / self.total * 100) if self.total else 0.0


@dataclass
class StudyLoadedEvent(BaseEvent):
    """Emitted when an entire study has been loaded successfully."""
    study_uid: str
    series_count: int


@dataclass
class StudyLoadFailedEvent(BaseEvent):
    """Emitted when DICOM loading encounters a fatal error."""
    path: str
    error: str


@dataclass
class SeriesSelectedEvent(BaseEvent):
    """Emitted when the user selects a series from the study browser."""
    series_uid: str


# ============================================================================
# Viewer / MPR events
# ============================================================================

@dataclass
class SliceChangedEvent(BaseEvent):
    """Emitted when the active slice index changes in any viewer."""
    series_uid: str
    plane: str          # "axial" | "coronal" | "sagittal"
    index: int


@dataclass
class WindowLevelChangedEvent(BaseEvent):
    """Emitted when window/level values are adjusted."""
    window: float
    level: float
    preset_name: str = "Custom"


@dataclass
class CrosshairMovedEvent(BaseEvent):
    """Emitted when the MPR crosshair position changes (world coordinates)."""
    x: float
    y: float
    z: float


# ============================================================================
# Processing events
# ============================================================================

@dataclass
class ProcessingStartedEvent(BaseEvent):
    """Emitted when an image processing operation begins."""
    operation_name: str


@dataclass
class ProcessingFinishedEvent(BaseEvent):
    """Emitted when an image processing operation completes."""
    operation_name: str
    success: bool
    error: str = ""


# ============================================================================
# Measurement events
# ============================================================================

@dataclass
class MeasurementAddedEvent(BaseEvent):
    """Emitted when a new measurement is placed."""
    measurement_id: str
    measurement_type: str   # "distance" | "angle" | "roi_rect" | …
    value: float
    unit: str


@dataclass
class MeasurementRemovedEvent(BaseEvent):
    """Emitted when a measurement is deleted."""
    measurement_id: str


# ============================================================================
# Segmentation events
# ============================================================================

@dataclass
class SegmentationUpdatedEvent(BaseEvent):
    """Emitted when the active segmentation mask is modified."""
    label_id: int


# ============================================================================
# Plugin events
# ============================================================================

@dataclass
class PluginLoadedEvent(BaseEvent):
    """Emitted when a plugin is discovered and loaded."""
    plugin_name: str
    plugin_version: str


@dataclass
class PluginErrorEvent(BaseEvent):
    """Emitted when a plugin fails to load or raises an exception."""
    plugin_name: str
    error: str


# ============================================================================
# Event Bus
# ============================================================================

class EventBus:
    """
    Thread-safe publish-subscribe event bus.

    Attributes
    ----------
    _handlers : dict[type, list[Handler]]
        Maps event types to lists of registered handler callables.
    _lock : threading.Lock
        Protects _handlers from concurrent modification.
    """

    def __init__(self) -> None:
        self._handlers: dict[type, list[Handler]] = defaultdict(list)
        self._lock = threading.Lock()

    # ── Subscription ────────────────────────────────────────────────────────

    def subscribe(self, event_type: Type[E], handler: Handler) -> None:
        """
        Register *handler* to be called whenever *event_type* is emitted.

        Parameters
        ----------
        event_type:
            The event class to listen for (must be a subclass of BaseEvent).
        handler:
            A callable that accepts a single argument of type *event_type*.
        """
        with self._lock:
            self._handlers[event_type].append(handler)
        log.debug("Subscribed {} to {}", handler.__qualname__, event_type.__name__)

    def unsubscribe(self, event_type: Type[E], handler: Handler) -> None:
        """Remove a previously registered handler."""
        with self._lock:
            handlers = self._handlers.get(event_type, [])
            try:
                handlers.remove(handler)
            except ValueError:
                log.warning(
                    "Handler {} was not registered for {}",
                    handler.__qualname__,
                    event_type.__name__,
                )

    # ── Emission ─────────────────────────────────────────────────────────────

    def emit(self, event: BaseEvent) -> None:
        """
        Dispatch *event* to all registered handlers.

        Handlers are called synchronously in registration order.
        Exceptions in one handler do not prevent others from running.

        Parameters
        ----------
        event:
            The event instance to dispatch.
        """
        event_type = type(event)
        with self._lock:
            handlers = list(self._handlers.get(event_type, []))

        log.debug("Emitting {} to {} handler(s)", event_type.__name__, len(handlers))

        for handler in handlers:
            try:
                handler(event)
            except Exception:
                log.exception(
                    "Error in handler {} while processing {}",
                    handler.__qualname__,
                    event_type.__name__,
                )

    def clear(self) -> None:
        """Remove all subscriptions. Useful in tests."""
        with self._lock:
            self._handlers.clear()


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
event_bus: EventBus = EventBus()
