# Medical Viewer

A desktop **DICOM CT viewer** for loading, inspecting, processing and exporting CT studies, written in Python 3.12 with PySide6, pydicom, NumPy/OpenCV/scikit-image and VTK.

Bachelor degree project. The focus is a clean, testable architecture (layered design, event bus, interfaces, dependency injection) around real medical-imaging concepts: Hounsfield Units, anatomical planes, and window/level.

> **Status:** work in progress. See [Feature status](#feature-status) for exactly what is wired into the UI and what exists only as a tested module.

---

## Contents

- [Feature status](#feature-status)
- [Installation](#installation)
- [Usage](#usage)
- [Export](#export)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Architecture](#architecture)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)

---

## Feature status

**Working in the UI**

| Area | What you get |
|---|---|
| DICOM loading | Open a folder or a single file; parallel scan (default 4 threads); metadata read first, pixel data loaded lazily when a series is selected |
| Slice ordering | Sorted by the Z value of `ImagePositionPatient`, not by filename |
| HU conversion | `HU = pixel * RescaleSlope + RescaleIntercept`, stored as a `float32` volume |
| MPR viewers | Axial, coronal and sagittal slice viewers in a 2x2 grid |
| Window / level | Right-drag in a viewer; 16 clinical presets are defined in `models/window_presets.py` |
| Study browser, metadata | Series tree and a searchable DICOM tag panel |
| Image processing | 31 filters in 6 categories, an auto-generated parameter UI, and a pipeline builder |
| Measurements | Distance, angle, rectangle / ellipse / circle / polygon ROI, HU sampler |
| Histogram | HU histogram of the current slice with the W/L band and statistics |
| 3D view | VTK volume rendering (6 presets) and Marching Cubes surface extraction. The viewer falls back to a placeholder if VTK is missing |
| **Export** | Slice, image stack, screenshot, STL/OBJ surface and DICOM Secondary Capture (`Ctrl+E`) |

**Implemented and unit-tested, but not yet connected to the UI**

| Area | State |
|---|---|
| Segmentation | 5 algorithms (threshold, region growing, watershed, connected components, morphological cleanup) and a 16-label `MaskStore` exist in `segmentation/`. There is no segmentation panel and no paint/erase mode in the viewer yet |
| Plugin framework | `plugins/plugin_manager.py` exists, but plugin discovery is not called at startup |

**Not implemented yet**

- Synchronised crosshair across the three planes
- Window/level preset dropdown in the toolbar (presets exist, only mouse adjustment is wired)
- Progressive loading, slice cache, background processing thread pool
- DICOM networking (PACS C-FIND / C-MOVE); files load from local disk only
- Packaging (PyInstaller)

> The GUI layer needs PySide6 and a display. It was developed against the code and unit tests; the automated tests do not launch the GUI (see [Testing](#testing)).

---

## Installation

Requires **Python 3.12+**.

```bash
cd medical_viewer

python -m venv .venv
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate             # Windows

pip install -r requirements.txt
python main.py
```

VTK is large (~150 MB). Without it the app still runs, and the 3D quadrant shows a placeholder.

---

## Usage

### Opening data

1. **File -> Open DICOM Folder...** (`Ctrl+O`) scans the folder and its subfolders.
2. **File -> Open DICOM File...** (`Ctrl+Shift+O`) opens a single file.
3. Progress shows in the status bar. Series appear in the **Study Browser**; click one to load it into the viewers.

### Viewer controls

| Action | Input |
|---|---|
| Next / previous slice | Mouse wheel, or `Up` / `Right` and `Down` / `Left` |
| Window / level | Right-drag (horizontal = window, vertical = level) |
| Pan | Left-drag |
| Zoom | Middle-drag, `Ctrl` + wheel, or `+` / `-` |
| Reset zoom and pan | `0` |
| Place a measurement point | `Ctrl` + left-click, using the tool chosen in the **Measurements** panel |

The pixel readout (HU and position) is shown in the status bar.

### Measurement tools

| Tool | Clicks | Result |
|---|---|---|
| Distance | 2 | mm |
| Angle | 3 (vertex is the middle point) | degrees |
| Rectangle / Ellipse / Circle ROI | 2 | area (mm^2) and HU statistics |
| Polygon ROI | 3+ | area (mm^2) and HU statistics |
| HU Sampler | 1 | HU value and tissue class |

Distances and areas use the `PixelSpacing` from the DICOM header. Measurements can be exported to JSON from the panel.

### Image processing

Pick a filter in the **Image Processing** panel, adjust its parameters, then **Apply Once** to preview it in the active viewer, or add it to the pipeline and **Run Pipeline**. Scrolling to another slice returns to the original image.

| Category | Filters |
|---|---|
| Contrast | Brightness, Contrast, Gamma, Histogram Equalisation, CLAHE |
| Noise reduction | Gaussian, Median, Bilateral, Non-Local Means |
| Sharpening | Unsharp Mask, Laplacian, High-Pass |
| Edge detection | Sobel, Scharr, Prewitt, Roberts, Canny, Laplacian of Gaussian, Gradient Magnitude |
| Morphology | Erosion, Dilation, Opening, Closing, Morphological Gradient, Top-Hat, Skeleton |
| Thresholding | Binary, Otsu, Adaptive, Multi-Level, Normalisation |

---

## Export

Open with **File -> Export...** or `Ctrl+E` (enabled once a study is loaded).

| Tab | Output | Notes |
|---|---|---|
| Single Slice | PNG, JPEG, TIFF, BMP | The current window/level is applied before saving |
| Image Stack | Numbered series (`slice_0000.png`, ...) | Runs in a background thread with a progress bar |
| Surface (3D) | STL (binary or ASCII), OBJ | Needs a surface extracted in the 3D viewer first |
| DICOM SC | `.dcm` Secondary Capture | Embeds patient name and Study UID; original tags are **not** copied |
| Screenshot | PNG | Captures the active viewer widget, including overlays |

The same functionality is available without the UI:

```python
from pathlib import Path
from services.export_service import ExportService

svc = ExportService()
svc.export_slice(volume[120], Path("out/slice.png"), window=400, level=40)
svc.export_stack(volume, Path("out/stack"), window=1500, level=-600, extension=".jpg")
```

---

## Configuration

Settings are read from environment variables (prefix `MV_`, nested keys separated by `__`) or a `.env` file in the project root.

```env
MV_DEBUG=true
MV_LOGGING__LEVEL=DEBUG
MV_DICOM__MAX_WORKERS=8
MV_UI__THEME=dark
```

Defined in `core/config.py`. Log files rotate automatically.

---

## Project structure

```
medical_viewer/
├── app/                 # Bootstrap: logging, filter registration, theme, DI wiring
├── core/                # Config, EventBus (15 typed events), exceptions, interfaces (ABCs), logger
├── models/              # Pydantic models (study/series/instance) and W/L presets
├── dicom/               # loader (parallel scan), organizer (group + sort), volume_builder (HU)
├── services/
│   ├── dicom_service.py     # load, cache, series selection
│   └── export_service.py    # 5 exporters + ExportService facade
├── processing/          # ImageFilter ABC, registry, pipeline, 31 filters
├── segmentation/        # 5 algorithms, MaskStore            (not yet in the UI)
├── measurements/        # 7 tools, MeasurementManager
├── visualization/       # HU histogram computation
├── rendering/           # transfer functions, VTK volume renderer, surface extractor
├── plugins/             # PluginManager                      (not yet wired at startup)
├── ui/
│   ├── main_window.py
│   ├── widgets/         # slice_viewer, viewport_grid, volume_viewport
│   ├── panels/          # study_browser, metadata, processing, measurements, histogram
│   └── dialogs/         # export_dialog
├── resources/themes/    # dark.qss
├── tests/unit/          # pytest unit tests
├── main.py              # entry point
├── pyproject.toml
└── requirements.txt
```

About 9,300 lines of production code in 59 modules, and 2,200 lines of tests.

---

## Architecture

Four layers; each depends only on the ones below it.

```
Presentation   ui/                       Qt widgets, no business logic
Service        services/                 DicomService, ExportService
Domain         dicom/ processing/ segmentation/ measurements/ rendering/ visualization/
Infrastructure core/                     EventBus, config, logging, exceptions, interfaces
```

- **Event bus.** Modules communicate through typed events (`StudyLoadedEvent`, `WindowLevelChangedEvent`, ...) rather than calling each other. The bus is plain Python, so non-UI code is testable without Qt.
- **Interfaces.** Subsystems are defined as ABCs in `core/interfaces.py` (`IExporter`, `IImageFilter`, ...).
- **Strategy + registry for filters.** A filter is one class that declares its parameters; the UI builds its controls from them, so adding a filter needs no UI code.
- **Dependency injection.** Services are created at startup and passed into the UI.
- **Lazy loading.** The directory scan uses `stop_before_pixels=True`; pixel data is read only when a series is selected.

### Qt threading rule

Background threads must not touch widgets. Use `QMetaObject.invokeMethod(self, "_slot", Qt.QueuedConnection)` or `postEvent`, and **decorate the target method with `@Slot()`**. Without `@Slot()`, PySide6 silently ignores the call: nothing updates and no error is shown.

### Adding a filter

```python
# processing/filters/my_filters.py
from processing.base import FilterParam, ImageFilter

class MyFilter(ImageFilter):
    @property
    def name(self): return "My Filter"
    @property
    def category(self): return "Contrast"
    @property
    def params(self): return [FilterParam(name="strength", label="Strength",
                                          type="float", default=1.0,
                                          minimum=0.0, maximum=5.0, step=0.1)]
    def _apply(self, image, strength=1.0, **_):
        return (image * strength).astype("float32")
```

Then add the class to the list in `processing/registry.py`. It appears in the panel automatically.

---

## Testing

```bash
pip install pytest
python -m pytest tests/ -o addopts=""
```

| File | Passing | Covers |
|---|---|---|
| `test_core.py` | 15 | Config, event bus, exceptions |
| `test_dicom.py` | 11 | Loader, organizer, metadata |
| `test_volume_builder.py` | 9 | HU conversion, volume shape |
| `test_processing.py` | 52 | Filters, pipeline |
| `test_measurements.py` | 48 | Tools, manager |
| `test_segmentation.py` | 39 | Algorithms, MaskStore |
| `test_histogram.py` | 19 | Histogram and statistics |
| `test_rendering.py` | 12 (+27 skipped) | Transfer functions; VTK tests |
| `test_export.py` | 47 (+6 skipped) | All exporters, async stack export |

**Current result: 252 passed, 33 skipped, 0 failed.** The 33 skipped tests need VTK and are skipped automatically when it is not installed.

What the tests do **not** cover: the Qt UI layer (no GUI is launched) and VTK rendering when VTK is absent. There are no integration tests yet (`tests/integration/` is empty). Treat the UI wiring as verified by code review and manual use, not by the test suite.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: PySide6` | Activate the virtualenv and run `pip install -r requirements.txt` |
| 3D quadrant shows "VTK unavailable" | `pip install vtk` |
| NL-Means fails with a PyWavelets error | `pip install PyWavelets` (listed in requirements) |
| Panels stay empty / progress stuck at 0% | A method used with `invokeMethod` is missing `@Slot()` |
| Folder loads with 0 series | Check it contains DICOM files and see the log file |
| Images too dark or washed out | Right-drag to adjust window/level, or check the histogram band |

---

## Roadmap

- [ ] Segmentation panel and paint/erase mode in the viewers
- [ ] Synchronised crosshair across planes
- [ ] Window/level preset dropdown in the toolbar
- [ ] Call plugin discovery at startup
- [ ] Integration tests (synthetic DICOM -> load -> volume -> export)
- [ ] Slice cache and background thread pool for processing
- [ ] User and developer guides in `docs/`
- [ ] PyInstaller packaging
- [ ] PACS networking; AI segmentation via the plugin system

---

## License

MIT.
