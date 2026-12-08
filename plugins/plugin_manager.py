"""
plugins/plugin_manager.py
=========================
Runtime plugin discovery and lifecycle management.

Design
------
* Scans the built-in ``plugins/builtin/`` directory and the user's
  ``~/.medical_viewer/plugins/`` directory for Python packages.
* Each plugin package must expose a ``register()`` function that returns
  an IPlugin subclass instance.
* Plugins are isolated: an exception in one plugin never prevents others
  from loading.
* The registry is a flat dict; plugins are identified by their unique name.

Usage
-----
    from plugins.plugin_manager import plugin_manager
    plugin_manager.discover()
    filters = plugin_manager.get_all_filters()
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Type

from core.events import PluginErrorEvent, PluginLoadedEvent, event_bus
from core.exceptions import PluginConflictError, PluginLoadError
from core.interfaces import IFilterPlugin, IPlugin, ISegmentationPlugin
from core.logger import get_logger

log = get_logger(__name__)

# Root of the built-in plugins sub-package
_BUILTIN_DIR = Path(__file__).parent / "builtin"


class PluginManager:
    """
    Discovers, loads, and manages IPlugin instances.

    Attributes
    ----------
    _registry : dict[str, IPlugin]
        Maps plugin.name → plugin instance.
    """

    def __init__(self) -> None:
        self._registry: dict[str, IPlugin] = {}

    # ── Discovery ─────────────────────────────────────────────────────────────

    def discover(self, user_dir: Path | None = None) -> None:
        """
        Scan built-in and user plugin directories and load all valid plugins.

        Parameters
        ----------
        user_dir:
            Path to the user's plugin directory.  Defaults to
            ``~/.medical_viewer/plugins``.
        """
        if user_dir is None:
            from core.config import settings
            user_dir = settings.plugins_dir

        search_dirs: list[Path] = []
        if _BUILTIN_DIR.exists():
            search_dirs.append(_BUILTIN_DIR)
        if user_dir.exists():
            search_dirs.append(user_dir)

        for directory in search_dirs:
            self._scan_directory(directory)

        log.info("Plugin discovery complete — {} plugin(s) loaded", len(self._registry))

    def _scan_directory(self, directory: Path) -> None:
        """Recursively scan *directory* for plugin packages/modules."""
        log.debug("Scanning plugin directory: {}", directory)

        for path in sorted(directory.iterdir()):
            # A plugin can be a package (directory with __init__.py) or a module
            if path.is_dir() and (path / "__init__.py").exists():
                self._load_plugin_from_path(path / "__init__.py", path.name)
            elif path.is_file() and path.suffix == ".py" and not path.name.startswith("_"):
                self._load_plugin_from_path(path, path.stem)

    def _load_plugin_from_path(self, module_path: Path, module_name: str) -> None:
        """Import a plugin module and call its ``register()`` function."""
        full_module_name = f"plugins.discovered.{module_name}"

        try:
            spec = importlib.util.spec_from_file_location(full_module_name, module_path)
            if spec is None or spec.loader is None:
                raise PluginLoadError(module_name, "Could not create module spec")

            module = importlib.util.module_from_spec(spec)
            sys.modules[full_module_name] = module
            spec.loader.exec_module(module)  # type: ignore[union-attr]

            register_fn = getattr(module, "register", None)
            if register_fn is None or not callable(register_fn):
                log.debug("Module '{}' has no register() function — skipping", module_name)
                return

            plugin: IPlugin = register_fn()
            self._register(plugin)

        except PluginConflictError:
            raise
        except Exception as exc:
            error_msg = str(exc)
            log.error("Failed to load plugin '{}': {}", module_name, error_msg)
            event_bus.emit(PluginErrorEvent(plugin_name=module_name, error=error_msg))

    def _register(self, plugin: IPlugin) -> None:
        """Add a plugin to the registry and call activate()."""
        if plugin.name in self._registry:
            raise PluginConflictError(plugin.name)

        try:
            plugin.activate()
            self._registry[plugin.name] = plugin
            log.info("Plugin loaded: {} v{}", plugin.display_name, plugin.version)
            event_bus.emit(
                PluginLoadedEvent(plugin_name=plugin.name, plugin_version=plugin.version)
            )
        except Exception as exc:
            log.error("Plugin '{}' raised during activate(): {}", plugin.name, exc)
            event_bus.emit(PluginErrorEvent(plugin_name=plugin.name, error=str(exc)))

    # ── Querying ──────────────────────────────────────────────────────────────

    def get_plugin(self, name: str) -> IPlugin | None:
        """Return the plugin with the given *name*, or None."""
        return self._registry.get(name)

    def get_all_plugins(self) -> list[IPlugin]:
        """Return all registered plugin instances."""
        return list(self._registry.values())

    def get_all_filters(self) -> list:
        """Collect IImageFilter instances from all IFilterPlugin instances."""
        filters = []
        for plugin in self._registry.values():
            if isinstance(plugin, IFilterPlugin):
                try:
                    filters.extend(plugin.get_filters())
                except Exception:
                    log.exception("Error getting filters from plugin '{}'", plugin.name)
        return filters

    def get_all_segmentation_algorithms(self) -> list:
        """Collect segmentation algorithms from all ISegmentationPlugin instances."""
        algorithms = []
        for plugin in self._registry.values():
            if isinstance(plugin, ISegmentationPlugin):
                try:
                    algorithms.extend(plugin.get_algorithms())
                except Exception:
                    log.exception(
                        "Error getting algorithms from plugin '{}'", plugin.name
                    )
        return algorithms

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def deactivate_all(self) -> None:
        """Call deactivate() on all plugins (called on application exit)."""
        for plugin in self._registry.values():
            try:
                plugin.deactivate()
            except Exception:
                log.exception("Error deactivating plugin '{}'", plugin.name)
        self._registry.clear()
        log.info("All plugins deactivated")


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
plugin_manager = PluginManager()
