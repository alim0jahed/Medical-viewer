"""
measurements/manager.py
========================
MeasurementManager — stores all measurements for the current study,
handles add/remove, and emits events on the application bus.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from core.events import MeasurementAddedEvent, MeasurementRemovedEvent, event_bus
from core.logger import get_logger
from measurements.tools import MeasurementResult

log = get_logger(__name__)


class MeasurementManager:
    """
    In-memory store for MeasurementResult objects.

    Thread-safe for concurrent reads; writes should occur on the Qt thread.
    """

    def __init__(self) -> None:
        self._measurements: dict[str, MeasurementResult] = {}

    # ── CRUD ─────────────────────────────────────────────────────────────────

    def add(self, result: MeasurementResult) -> None:
        """Store *result* and emit MeasurementAddedEvent."""
        self._measurements[result.measurement_id] = result
        event_bus.emit(
            MeasurementAddedEvent(
                measurement_id=result.measurement_id,
                measurement_type=result.tool_name,
                value=result.value,
                unit=result.unit,
            )
        )
        log.debug("Measurement added: {} = {:.2f} {}", result.tool_name, result.value, result.unit)

    def remove(self, measurement_id: str) -> None:
        """Remove measurement by ID and emit MeasurementRemovedEvent."""
        if measurement_id in self._measurements:
            del self._measurements[measurement_id]
            event_bus.emit(MeasurementRemovedEvent(measurement_id=measurement_id))
            log.debug("Measurement removed: {}", measurement_id)

    def clear(self) -> None:
        """Remove all measurements."""
        for mid in list(self._measurements.keys()):
            self.remove(mid)

    def get(self, measurement_id: str) -> Optional[MeasurementResult]:
        return self._measurements.get(measurement_id)

    def all(self) -> list[MeasurementResult]:
        return list(self._measurements.values())

    def __len__(self) -> int:
        return len(self._measurements)

    # ── Persistence ──────────────────────────────────────────────────────────

    def save_json(self, path: Path) -> None:
        """Export all measurements to a JSON file."""
        data = []
        for m in self._measurements.values():
            data.append({
                "id": m.measurement_id,
                "tool": m.tool_name,
                "value": m.value,
                "unit": m.unit,
                "extra": m.extra,
            })
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        log.info("Saved {} measurements to {}", len(data), path)

    def load_json(self, path: Path) -> int:
        """Load measurements from a JSON file. Returns count loaded."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        loaded = 0
        for item in raw:
            result = MeasurementResult(
                tool_name=item.get("tool", "Unknown"),
                measurement_id=item.get("id", ""),
                value=float(item.get("value", 0.0)),
                unit=item.get("unit", ""),
                extra=item.get("extra", {}),
            )
            self._measurements[result.measurement_id] = result
            loaded += 1
        log.info("Loaded {} measurements from {}", loaded, path)
        return loaded
