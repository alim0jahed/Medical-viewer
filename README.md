# Medical Viewer

A Python-based desktop application for loading, visualizing, processing, and analyzing **DICOM CT studies**.

Medical Viewer provides a modular environment for medical image visualization and processing, combining multiplanar reconstruction (MPR), Hounsfield Unit (HU) analysis, image processing, anatomical measurements, segmentation algorithms, and 3D visualization.

Built with **Python 3.12, PySide6, pydicom, NumPy, OpenCV, scikit-image, and VTK**.

> **Project type:** Bachelor's Degree Project  
> **Status:** Work in Progress  
> **License:** MIT

---

## Overview

Medical Viewer is designed to provide a structured and extensible environment for working with medical imaging data, particularly CT scans stored in the DICOM format.

Beyond image visualization, the project focuses on implementing core medical imaging concepts and establishing a maintainable software architecture.

The application combines two main objectives:

- **Medical Imaging:** DICOM data handling, HU conversion, multiplanar reconstruction, image processing, measurements, segmentation, and 3D visualization.
- **Software Engineering:** Layered architecture, separation of concerns, event-driven communication, interfaces, dependency injection, and unit testing.

## Features

### 1. DICOM Data Management

- Load individual DICOM files or entire directories.
- Recursively scan directories for DICOM studies.
- Parallel metadata scanning with configurable worker threads.
- Lazy pixel-data loading to reduce unnecessary memory usage.
- Automatic grouping of DICOM instances into studies and series.
- Slice ordering based on `ImagePositionPatient`.
- Searchable DICOM metadata and tag inspection.

### 2. Image Visualization and MPR

- Axial, coronal, and sagittal views.
- Multiplanar reconstruction (MPR) in a 2×2 viewport layout.
- Interactive window/level adjustment.
- 16 predefined window/level presets.
- Pan, zoom, and slice navigation.
- HU and image-position readouts.

### 3. Hounsfield Unit Processing

CT pixel values are converted into Hounsfield Units using the DICOM rescale parameters:

\[
HU = PixelValue \times RescaleSlope + RescaleIntercept
\]

- Conversion into `float32` volumes.
- HU-based image analysis.
- HU histogram visualization.
- Tissue classification through HU sampling.

### 4. Image Processing

The application provides 31 image-processing filters organized into six categories.

| Category | Available Filters |
|---|---|
| Contrast Enhancement | Brightness, Contrast, Gamma, Histogram Equalization, CLAHE |
| Noise Reduction | Gaussian, Median, Bilateral, Non-Local Means |
| Sharpening | Unsharp Mask, Laplacian, High-Pass |
| Edge Detection | Sobel, Scharr, Prewitt, Roberts, Canny, Laplacian of Gaussian, Gradient Magnitude |
| Morphological Operations | Erosion, Dilation, Opening, Closing, Morphological Gradient, Top-Hat, Skeleton |
| Thresholding | Binary, Otsu, Adaptive, Multi-Level, Normalization |

**Processing capabilities:**
- Automatic parameter-based UI generation.
- Individual filter execution and preview.
- Configurable processing pipelines.
- Sequential execution of multiple filters.

### 5. Measurements and ROI Analysis

Interactive tools for measuring anatomical structures and image regions.

| Tool | Functionality |
|---|---|
| Distance | Two-point measurement in millimeters |
| Angle | Three-point angular measurement |
| Rectangle ROI | Area and HU statistics |
| Ellipse ROI | Area and HU statistics |
| Circle ROI | Area and HU statistics |
| Polygon ROI | Area and HU statistics |
| HU Sampler | HU value and tissue classification |

Measurements use the DICOM `PixelSpacing` metadata for spatial calculations.

Measurement results can be exported as JSON.

### 6. Segmentation

The segmentation module contains five implemented and unit-tested algorithms:

- Threshold-based segmentation
- Region Growing
- Watershed
- Connected Components
- Morphological Cleanup

A `MaskStore` implementation supports up to 16 segmentation labels.

**Current limitation:** The segmentation algorithms and data structures are implemented and tested but are not yet connected to the graphical interface.

### 7. Histogram Analysis

- HU histogram computation.
- Histogram visualization for the current slice.
- Window/level range visualization.
- Statistical analysis of image intensity values.

### 8. 3D Visualization

Powered by VTK:

- 3D volume rendering.
- Six predefined rendering presets.
- Marching Cubes surface extraction.
- 3D surface visualization.

The 3D viewer displays a placeholder when VTK is unavailable.

### 9. Export

Export functionality is available through the application interface using `Ctrl + E`.

| Export Type | Supported Formats |
|---|---|
| Single Slice | PNG, JPEG, TIFF, BMP |
| Image Stack | Numbered PNG/JPEG image sequences |
| 3D Surface | STL (ASCII/Binary), OBJ |
| DICOM Secondary Capture | DICOM (.dcm) |
| Screenshot | PNG |

Additional capabilities:
- Window/level application before image export.
- Background image-stack exporting with progress indication.
- Screenshot capture including viewer overlays.

---

## Feature Status

The following table distinguishes between features available in the graphical interface, implemented modules, and planned functionality.

### Integrated into the UI

| Feature | Status |
|---|---|
| DICOM file and folder loading | Implemented |
| DICOM metadata inspection | Implemented |
| Automatic slice ordering | Implemented |
| HU conversion | Implemented |
| Axial, coronal, sagittal visualization | Implemented |
| Window/level adjustment | Implemented |
| Image-processing panel | Implemented |
| Processing pipeline builder | Implemented |
| Measurement tools | Implemented |
| HU histogram | Implemented |
| 3D volume rendering | Implemented |
| Surface extraction | Implemented |
| Image and study export | Implemented |

### Implemented and Unit-Tested (Not Yet Integrated into UI)

| Feature | Status |
|---|---|
| Segmentation algorithms | Implemented |
| 16-label MaskStore | Implemented |
| Plugin management framework | Implemented |

### Planned Features

- Synchronized crosshair navigation across anatomical planes.
- Window/level preset dropdown in the toolbar.
- Segmentation panel and interactive paint/erase tools.
- Plugin discovery during application startup.
- Progressive loading and slice caching.
- Background processing thread pool.
- DICOM networking (PACS C-FIND / C-MOVE).
- PyInstaller application packaging.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12+ | Core programming language |
| PySide6 | Desktop GUI development |
| pydicom | DICOM file handling and metadata extraction |
| NumPy | Numerical operations and volume processing |
| OpenCV | Image-processing operations |
| scikit-image | Image processing and segmentation |
| VTK | 3D rendering and surface extraction |
| Pydantic | Data validation and modeling |
| pytest | Unit testing |

---

## Installation

### Requirements

- Python 3.12 or later
- pip
- Git
- VTK (optional, required for 3D visualization)

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/medical-viewer.git
cd medical-viewer
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python main.py
```

**Note:** VTK is a relatively large dependency (approximately 150 MB). The application can run without it, but 3D visualization will be unavailable.

---

## Usage

### Opening a DICOM Study

1. Launch the application.
2. Select **File → Open DICOM Folder** or press `Ctrl + O`.
3. Alternatively, select **File → Open DICOM File** or press `Ctrl + Shift + O`.
4. Wait for the metadata scanning process to complete.
5. Select a series from the Study Browser to load it into the viewers.

### Viewer Controls

| Action | Input |
|---|---|
| Next / Previous Slice | Mouse Wheel or Arrow Keys |
| Window / Level | Right Mouse Button + Drag |
| Pan | Left Mouse Button + Drag |
| Zoom | Middle Mouse Button + Drag |
| Zoom | `Ctrl` + Mouse Wheel |
| Zoom In / Out | `+` / `-` |
| Reset Zoom and Pan | `0` |

### Measurement Controls

1. Select a measurement tool from the Measurements panel.
2. Hold `Ctrl` and click on the viewer to place measurement points.
3. Complete the measurement according to the selected tool.
4. View the calculated measurements and export results as JSON.

### Image Processing

1. Select a filter from the Image Processing panel.
2. Adjust its parameters.
3. Select **Apply Once** to preview the filter.
4. Alternatively, add filters to the processing pipeline.
5. Select **Run Pipeline** to execute the sequence.

---

## Project Architecture

The application follows a layered architecture designed to separate presentation, business logic, and infrastructure concerns.

```text
Presentation Layer
        |
        v
    UI (PySide6)
        |
        v
   Service Layer
        |
        v
    Domain Layer
        |
        v
Infrastructure Layer
```

### Architectural Components

| Layer | Responsibility |
|---|---|
| Presentation | GUI components, viewers, panels, and dialogs |
| Services | Application workflows, DICOM operations, and exports |
| Domain | Medical imaging, processing, segmentation, measurements, and rendering |
| Infrastructure | Configuration, logging, events, interfaces, and exceptions |

### Design Principles and Patterns

**Event-Driven Architecture**

A typed EventBus enables communication between application modules without requiring direct dependencies. It currently supports 15 typed events.

**Interface-Based Design**

Abstract base classes define subsystem contracts in `core/interfaces.py`, including image filters and exporters.

**Strategy Pattern and Filter Registry**

Each image-processing filter is implemented as an independent class with its own parameters. The registry enables automatic discovery and parameter-based UI generation.

**Dependency Injection**

Application services are initialized during startup and injected into the components that require them.

**Lazy Loading**

DICOM metadata is scanned using `stop_before_pixels=True`. Pixel data is loaded only when the corresponding series is selected.

### Qt Threading Considerations

Background threads must not directly modify GUI widgets.

Cross-thread UI updates use queued Qt connections through `QMetaObject.invokeMethod()` or event posting. Target methods must be decorated with `@Slot()` to ensure proper invocation.

---

## Project Structure

```text
medical-viewer/
│
├── app/                    # Application bootstrap and dependency wiring
│
├── core/                   # Configuration, EventBus, interfaces, exceptions
│
├── models/                 # Pydantic models and window/level presets
│
├── dicom/                  # DICOM loading, organization, and volume building
│
├── services/
│   ├── dicom_service.py    # DICOM loading and series management
│   └── export_service.py   # Image, volume, and surface exporters
│
├── processing/             # Image filters, registry, and pipelines
│
├── segmentation/           # Segmentation algorithms and MaskStore
│
├── measurements/           # Measurement tools and manager
│
├── visualization/          # Histogram computation and analysis
│
├── rendering/              # VTK volume rendering and surface extraction
│
├── plugins/                # Plugin management framework
│
├── ui/
│   ├── main_window.py
│   ├── widgets/             # Slice viewers and viewport components
│   ├── panels/              # Study browser, metadata, processing, etc.
│   └── dialogs/             # Export dialogs
│
├── resources/
│   └── themes/              # Application stylesheets
│
├── tests/
│   └── unit/                # Unit tests
│
├── main.py                  # Application entry point
├── pyproject.toml
└── requirements.txt
```

---

## Testing

The project uses `pytest` for automated unit testing.

Run the test suite:

```bash
pip install pytest
python -m pytest tests/
```

### Test Results

| Test Module | Passed | Skipped |
|---|---:|---:|
| Core | 15 | 0 |
| DICOM | 11 | 0 |
| Volume Builder | 9 | 0 |
| Image Processing | 52 | 0 |
| Measurements | 48 | 0 |
| Segmentation | 39 | 0 |
| Histogram | 19 | 0 |
| Rendering | 12 | 27 |
| Export | 47 | 6 |
| **Total** | **252** | **33** |

**Current test result: 252 passed, 33 skipped, 0 failed.**

The skipped tests require VTK and are skipped automatically when VTK is unavailable.

> **Testing scope:** The current automated suite focuses on unit testing. The Qt graphical interface is not launched during automated testing, and integration tests have not yet been implemented.

---

## Troubleshooting

| Problem | Possible Solution |
|---|---|
| `ModuleNotFoundError: PySide6` | Activate the virtual environment and install requirements |
| VTK unavailable in the 3D viewer | Install VTK using `pip install vtk` |
| NL-Means processing error | Ensure PyWavelets is installed |
| Empty panels or progress stuck at 0% | Check that Qt methods invoked across threads use `@Slot()` |
| No series detected | Verify the selected directory contains valid DICOM files |
| Images appear too dark or washed out | Adjust window/level settings |

---

## Roadmap

- [ ] Interactive segmentation panel.
- [ ] Paint and erase segmentation tools.
- [ ] Synchronized crosshair navigation.
- [ ] Window/level preset selection in the toolbar.
- [ ] Plugin discovery during startup.
- [ ] Integration testing (synthetic DICOM → loading → volume construction → export).
- [ ] Slice caching and background processing.
- [ ] Documentation for users and developers.
- [ ] PyInstaller packaging.
- [ ] PACS networking support.
- [ ] AI-based segmentation through the plugin framework.

---

## License

This project is licensed under the MIT License.

See the `LICENSE` file for details.

---

## Acknowledgements

Developed as a Bachelor's Degree Project, combining software engineering principles with practical medical image processing and visualization.
