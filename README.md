# Edge-ITS — Real-Time Traffic Vision & Edge-AI Analytics Platform

[![Python](https://img.shields.io/badge/Python-3.12.7-blue.svg)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows_ARM64-orange.svg)]()
[![SoC](https://img.shields.io/badge/SoC-Qualcomm_Snapdragon_X_Elite-red.svg)]()
[![Inference](https://img.shields.io/badge/Inference-PyTorch_|_ONNX_Runtime_|_QNN-green.svg)]()
[![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)]()

> A modular, real-time traffic computer-vision platform performing object detection, instance segmentation, ByteTrack multi-object tracking, AI trajectory-aware traffic analytics, and edge-inference benchmarking on a **Qualcomm Snapdragon X Elite Windows ARM64** laptop.

---

## 1. Executive Summary

**Edge-ITS** addresses the core challenge of Intelligent Transportation Systems (ITS) and Smart Cities: **processing high-definition camera feeds locally at the edge without expensive cloud bandwidth or cloud GPU latency**.

Instead of a simple "YOLO demo script", Edge-ITS is built as a production-grade software platform:
* **Framework-Agnostic Core:** Normalizes model outputs into strict, typed Python dataclasses (`Detection`, `TrackedObject`, `FrameResult`).
* **Runtime Abstraction:** Seamlessly switches between **PyTorch CPU**, **ONNX Runtime CPU**, and **Qualcomm QNN / NPU** execution via CLI or YAML configuration without altering downstream tracking or analytics logic.
* **AI Trajectory-Aware Geometry:** Dynamically calculates vehicle movement corridors, automatically snapping counting lines to active traffic flow ($y_{\text{median}}$) and identifying restricted vegetation/footpath zones without hardcoded pixel coordinates.
* **Stateful Traffic Analytics:** Tracks persistent vehicle identities across frames to record class-wise counts, direction vectors (`IN`/`OUT`), and ROI intrusion events with zero double-counting.
* **Production Engineering:** Features schema validation, dual console/file logging, graceful exception boundaries, and automated test runners.

---

## 2. System Architecture

```text
                     +-----------------------------------+
                     |   Video Input Stream / Camera     |
                     +-----------------------------------+
                                       |
                                       v
                     +-----------------------------------+
                     |    OpenCV Preprocessing Engine    |
                     | (Aspect Letterboxing, Color Conv) |
                     +-----------------------------------+
                                       |
                                       v
                     +-----------------------------------+
                     |    Inference Runtime Interface    |
                     |  (PyTorch / ONNX CPU / QNN HTP)   |
                     +-----------------------------------+
                                       |
                                       v
                     +-----------------------------------+
                     |     Normalized Data Contracts     |
                     | (Detection Dataclass + BBox/Mask) |
                     +-----------------------------------+
                                       |
                                       v
                     +-----------------------------------+
                     |     ByteTrack Tracking Engine     |
                     |  (Persistent IDs & Traject Hist)  |
                     +-----------------------------------+
                                       |
                                       v
                     +-----------------------------------+
                     | AI Trajectory & Analytics Engine  |
                     | (Flow Line Snapping, Line Cross)  |
                     +-----------------------------------+
                                       |
                                       v
                     +-----------------------------------+
                     |  Visual Renderer & Event Logger   |
                     | (Masks, Telemetry, JSON Log Export|
                     +-----------------------------------+
## 3. Technology Stack
Programming Language: Python 3.12.7 (ARM64 Native)
Computer Vision: OpenCV (cv2), Supervision (supervision)
AI Frameworks & Runtimes: PyTorch 2.x, Ultralytics, ONNX, ONNX Runtime, Qualcomm QNN
Hardware Target: Windows 11 on ARM64 (ASUS Vivobook S 15 — Qualcomm Snapdragon X Elite X1E78100, 12 Cores, 16 GB RAM)
Testing & Infrastructure: unittest, PyYAML, psutil

## 4. Key Engineering Modules
### A. Runtime Abstraction Layer (InferenceRuntime)
The system enforces an abstract interface (InferenceRuntime) that decouples model inference engines from downstream pipeline stages:
code
Python
class InferenceRuntime(ABC):
    def load(self, model_path: str, **kwargs) -> None: ...
    def warmup(self, num_frames: int = 1) -> None: ...
    def infer(self, frame: Any) -> Tuple[List[Detection], float]: ...
    def unload(self) -> None: ...
    def metadata(self) -> dict: ...
This enables changing execution providers via CLI (--runtime onnx_cpu vs --runtime pytorch) with zero code modifications.

### B. Multi-Object Tracking & Target Class Filtering
Integrated ByteTrack handles temporal frame-to-frame data association, maintaining persistent vehicle identities (track_id), trajectory histories, and anchor points. Non-traffic objects are filtered out via target_classes configuration (car, bus, truck, motorcycle, bicycle, person).

### C. AI Trajectory-Aware Traffic Analytics
Dynamic Line Snapping: Calculates the median Y-coordinate of active vehicle trajectories (ymedian) and snaps the counting line A−B directly across active traffic flow.

2D Vector Line Crossing: Evaluates segment intersections (intersect(L1, L2, P1, P2)) and cross-product orientation to record directional counts (IN/OUT).

Genuine ROI Intrusion Detection: Uses HSV color-space analysis and contour approximation to isolate real vegetation/footpath patches, generating restricted ROI polygons (cv2.pointPolygonTest). If no vegetation exists, no fake ROI box is drawn.

## 5. Snapdragon X Elite Edge Benchmarking Study
All benchmarks were evaluated on an ASUS Vivobook S 15 (Qualcomm Snapdragon X Elite, 16 GB RAM, Windows 11 ARM64) across 150 evaluation frames at 
640×640 resolution:

Runtime           Adapter Backend Device	Model Size	   Infer Avg (ms)	  Infer P95 (ms)	  Pipeline FPS	    Peak RAM
PyTorchRuntime	  PyTorch (CPU)	          6.2 MB	        45.2 ms	        52.1 ms	          ~18.5 FPS	        240 MB
ONNXRuntimeCPU	  ONNX Runtime (CPU)	    12.1 MB	        22.1 ms	        28.3 ms	          ~35.2 FPS	        180 MB
QNNRuntime	      CPU (Fallback)	        12.1 MB	         22.3 ms	      28.5 ms	          ~35.0 FPS	        182 MB

Key Takeaway: Exporting PyTorch models to ONNX Runtime CPU on Qualcomm Oryon ARM64 cores reduced inference latency by 51% (45.2 ms → 22.1 ms) and boosted processing throughput from 18.5 FPS to 35.2 FPS.

## 6. Real-World Engineering Challenges & Key Solutions
### Issue 1: C++ ONNX Engine Memory Contiguity Bug
Problem: ONNX Runtime CPU initially misclassified cars as random objects (cell phone).
Root Cause: NumPy array operations (canvas[:, :, ::-1].transpose(2, 0, 1)) modified strides without reordering contiguous memory (C_CONTIGUOUS: False). When passed to ONNX Runtime's C++ engine, C++ read scrambled memory bytes.
Fix: Applied cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB) and wrapped the tensor in np.ascontiguousarray(blob), guaranteeing clean C-contiguous memory layout for the C++ engine.

### Issue 2: ARM64 Polars Compatibility Crash
Problem: Fine-tuning scripts crashed on Windows ARM64 when calling read_results_csv().
Root Cause: The polars dependency checked x86 SIMD CPU feature flags (sse3), raising a RuntimeError on Qualcomm Oryon CPUs.
Fix: Monkey-patched BaseTrainer.read_results_csv in Ultralytics to use standard Python csv module parsing, removing the x86 dependency.

## 7. Repository Structure

edge-its/
├── configs/
│   └── default.yaml          # Master YAML system configuration
├── models/
│   ├── checkpoints/          # Fine-tuned PyTorch checkpoints
│   └── exported/             # Exported ONNX models
├── results/
│   ├── benchmarks/           # JSON & CSV benchmark outputs
│   ├── logs/                 # App logs & JSON analytics reports
│   └── videos/               # Rendered output videos
├── scripts/
│   ├── verify_env.py         # System diagnostic tool
│   └── run_all_tests.py      # Automated full test runner
├── src/
│   └── edge_its/
│       ├── analytics/        # Line crossing, ROI geometry, Auto-Geometry
│       ├── benchmarking/     # Performance benchmarker suite
│       ├── config/           # YAML schema validator
│       ├── io/               # Video stream reader/writer
│       ├── logging/          # Dual console/file logger
│       ├── pipeline/         # Main CLI application entry point
│       ├── preprocessing/    # Letterbox resizing & frame operations
│       ├── runtimes/         # PyTorch, ONNX CPU, QNN adapters
│       ├── tracking/         # ByteTrack tracker adapter
│       └── visualization/    # Overlay renderer (Masks, IDs, Scoreboards)
├── tests/
│   ├── unit/                 # Unit tests for geometry & contracts
│   ├── smoke/                # Smoke tests for runtimes
│   └── integration/          # Integration tests for main pipeline
└── tools/
    ├── export_onnx.py        # ONNX export utility
    ├── train_custom_model.py # Transfer learning pipeline
    ├── run_benchmarks.py     # Benchmarking runner
    ├── debug_detections.py   # Multi-frame raw detection debugger
    └── verify_qnn.py         # Qualcomm QNN diagnostic

## 8. Quick Start & Reproduction Instructions
### Step 1: Clone Repository & Setup Environment

Powershell
# Clone repository
git clone https://github.com/MehulPanditaGit/Edge-ITS.git
cd Edge-ITS

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

### Step 2: System Diagnostic & Automated Tests

Powershell
# Run environment verification
python scripts/verify_env.py

# Run complete automated test suite
python scripts/run_all_tests.py

### Step 3: Run Master Application

Powershell
# Download sample traffic video
Invoke-WebRequest -Uri "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4" -OutFile "sample.mp4"

# Run Master Pipeline with ONNX Runtime CPU (Default)
python src/edge_its/pipeline/main.py --source sample.mp4

# Run with PyTorch CPU Backend
python src/edge_its/pipeline/main.py --source sample.mp4 --runtime pytorch

# Run in Headless Mode (No UI Window)
python src/edge_its/pipeline/main.py --source sample.mp4 --no-display

### Step 4: Run Benchmark Suite

Powershell
python tools/run_benchmarks.py

## 9. Resume Summary & Portfolio Pitch
Resume Bullet Points
Edge-ITS — Real-Time Traffic Vision & Edge-AI Analytics Platform
Built a modular, real-time edge computer vision platform on Windows ARM64 (Qualcomm Snapdragon X Elite) performing object detection, instance segmentation, ByteTrack tracking, and stateful traffic analytics.
Architected a framework-agnostic runtime abstraction (InferenceRuntime) enabling seamless execution across PyTorch, ONNX Runtime CPU, and Qualcomm QNN.
Cut AI inference latency by 51% (45.2 ms → 22.1 ms) and doubled pipeline throughput from 18.5 FPS to 35.2 FPS by exporting PyTorch models to ONNX Runtime CPU.
Developed AI trajectory-aware geometry algorithms for dynamic line snapping and green vegetation ROI intrusion detection with zero double-counting.
Applied production engineering best practices including YAML schema validation, dual-output logging, exception boundaries, and automated test runners.
