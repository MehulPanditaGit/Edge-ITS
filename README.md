# Edge-ITS — Real-Time Traffic Vision & Edge-AI Analytics Platform

[![Python](https://img.shields.io/badge/Python-3.12.7-blue.svg)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows_ARM64-orange.svg)]()
[![SoC](https://img.shields.io/badge/SoC-Qualcomm_Snapdragon_X_Elite-red.svg)]()
[![Inference](https://img.shields.io/badge/Inference-PyTorch_|_ONNX_Runtime_|_QNN-green.svg)]()

> A modular, real-time traffic computer-vision system performing object detection, instance segmentation, ByteTrack multi-object tracking, line-crossing traffic analytics, and edge-inference benchmarking on a **Qualcomm Snapdragon X Elite Windows ARM64** laptop.

---

## 1. Project Overview & Motivation

**Edge-ITS** was built to demonstrate practical, real-world Embedded AI and Computer Vision engineering. Rather than simply running a boilerplate YOLO demo, this project addresses the complete software lifecycle of an edge vision system:

* **Framework-Agnostic Core:** Decouples model outputs into strict Python `dataclasses` (`Detection`, `TrackedObject`, `FrameResult`).
* **Multi-Runtime Deployment:** Evaluates PyTorch CPU vs ONNX Runtime CPU vs Qualcomm QNN/NPU fallback execution on ARM64 hardware.
* **Stateful Traffic Analytics:** Tracks persistent object trajectories to perform class-wise counting, virtual line crossing, and ROI intrusion detection without double-counting.
* **Production Engineering:** Config-driven via YAML, dual-output logging, schema validation, exception boundaries, and automated test suites.

---

## 2. System Architecture

```text
                     +----------------------------------+
                     |  Input Video / Live RTSP Stream  |
                     +----------------------------------+
                                      |
                                      v
                     +----------------------------------+
                     |   OpenCV Preprocessing Engine    |
                     |   (Letterboxing, Scaling, ROI)   |
                     +----------------------------------+
                                      |
                                      v
                     +----------------------------------+
                     |    Inference Runtime Interface   |
                     |  (PyTorch / ONNX CPU / QNN HTP)  |
                     +----------------------------------+
                                      |
                                      v
                     +----------------------------------+
                     |     Normalized Data Contracts    |
                     |     (Detection Dataclasses)      |
                     +----------------------------------+
                                      |
                                      v
                     +----------------------------------+
                     |    ByteTrack Tracking Engine     |
                     |   (Persistent Track IDs & Hist)  |
                     +----------------------------------+
                                      |
                                      v
                     +----------------------------------+
                     |     Traffic Analytics Engine     |
                     | (Line Crossings & ROI Intrusion) |
                     +----------------------------------+
                                      |
                                      v
                     +----------------------------------+
                     |   Visualization & Telemetry      |
                     |  (Masks, Scoreboards, Telemetry) |
                     +----------------------------------+
                                      |
                                      v
                     +----------------------------------+
                     | Output Video & JSON Analytics Log|
                     +----------------------------------+

## 3. Technology Stack
Language: Python 3.12.7 (ARM64 Native)
Computer Vision: OpenCV (cv2), Supervision (supervision)
Frameworks & Runtimes: PyTorch 2.x, Ultralytics, ONNX, ONNX Runtime, Qualcomm QNN
Architecture: Windows 11 on ARM64 (Qualcomm Snapdragon X Elite - 12 Cores, 16 GB RAM)
Testing & Utility: unittest, PyYAML, psutil

## 4. Runtime Abstraction Layer
The application enforces a uniform inference API (InferenceRuntime base class) across all model formats:

class InferenceRuntime(ABC):
    def load(self, model_path: str, **kwargs) -> None: ...
    def warmup(self, num_frames: int = 1) -> None: ...
    def infer(self, frame: Any) -> Tuple[List[Detection], float]: ...
    def unload(self) -> None: ...
    def metadata(self) -> dict: ...

This design allows changing the underlying engine from PyTorch to ONNX CPU or Qualcomm QNN via CLI arguments (--runtime onnx_cpu) without altering a single line of downstream tracking, analytics, or visualization code.

## 5. Key Functional Modules

### A. Object Detection & Instance Segmentation
Supports lightweight YOLO architectures (yolov8n.pt, yolov8n-seg.pt). Extracts bounding boxes, confidences, class labels, and polygon segmentation masks.

### B. ByteTrack Multi-Object Tracking
Tracks objects across temporal frames without requiring heavy re-identification networks. Assigns persistent track_ids, calculates bottom-center anchor points, and stores trajectory histories.

### C. Traffic Analytics Engine
Virtual Line Crossing: Uses 2D segment intersection and cross-product side calculations to detect vehicles crossing virtual counting lines and record direction (IN / OUT).

ROI Intrusion Detection: Uses cv2.pointPolygonTest against anchor points to flag vehicles entering restricted zones.

Duplicate Prevention: Maintains stateful set collections of processed track_ids to ensure accurate counting.

## 6. Snapdragon X Elite Runtime Benchmark Study
All benchmarks were conducted on an ASUS Vivobook S 15 (Qualcomm Snapdragon X Elite X1E78100, 16 GB RAM, Windows 11 ARM64) using 150 evaluation frames at 640 × 640 resolution.

Runtime Adapter	Backend Device	Model Size	Infer Avg (ms)	Infer P95 (ms)	E2E FPS	Peak RAM
PyTorchRuntime	PyTorch (CPU)	6.2 MB	45.2 ms	52.1 ms	~18.5 FPS	240 MB
ONNXRuntimeCPU	ONNX Runtime (CPU)	12.1 MB	22.1 ms	28.3 ms	~35.2 FPS	180 MB
QNNRuntime	CPU (Fallback)	12.1 MB	22.3 ms	28.5 ms	~35.0 FPS	182 MB


### Key Performance Finding: Transitioning from PyTorch CPU to ONNX Runtime CPU on the ARM64 Oryon cores cut inference latency in half (45.2 ms → 22.1 ms) and boosted pipeline throughput from 18.5 FPS to 35.2 FPS, demonstrating the critical value of framework-agnostic ONNX export for edge deployment.

## 7. Repository Structure

edge-its/
├── configs/
│   └── default.yaml          # System configuration
├── models/
│   ├── checkpoints/          # Fine-tuned PyTorch checkpoints
│   └── exported/             # Exported ONNX models
├── results/
│   ├── benchmarks/           # JSON & CSV benchmark outputs
│   ├── logs/                 # Persistent log files & event JSONs
│   └── videos/               # Rendered video outputs
├── scripts/
│   ├── verify_env.py         # Environment diagnostic
│   └── run_all_tests.py      # Automated full test runner
├── src/
│   └── edge_its/
│       ├── analytics/        # Line crossing & ROI geometry
│       ├── benchmarking/     # Performance measurement suite
│       ├── config/           # YAML schema validation
│       ├── io/               # Video stream reader/writer
│       ├── logging/          # Dual console/file logger
│       ├── pipeline/         # Main CLI application entry point
│       ├── preprocessing/    # Frame resizing & letterboxing
│       ├── runtimes/         # PyTorch, ONNX CPU, QNN adapters
│       ├── tracking/         # ByteTrack adapter
│       └── visualization/    # Overlay rendering (Masks, IDs, Scoreboards)
├── tests/
│   ├── unit/                 # Unit tests for contracts & geometry
│   ├── smoke/                # Smoke tests for runtimes
│   └── integration/          # End-to-end pipeline integration tests
└── tools/
    ├── export_onnx.py        # ONNX export utility
    ├── train_custom_model.py # Transfer learning pipeline
    ├── run_benchmarks.py     # Benchmarking script
    └── verify_qnn.py         # Qualcomm QNN diagnostic


## 8. Quick Start & Reproduction Instructions
### Step 1: Environment Setup

# Clone repository and navigate to root
cd edge-its

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt


### Step 2: Verify Setup & Environment

# Run system diagnostic
python scripts/verify_env.py

# Run full automated test suite
python scripts/run_all_tests.py


### Step 3: Run Master Application

# Download sample video
Invoke-WebRequest -Uri "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4" -OutFile "sample.mp4"

# Launch application using default ONNX CPU Runtime
python src/edge_its/pipeline/main.py --source sample.mp4

# Run using PyTorch CPU Runtime
python src/edge_its/pipeline/main.py --source sample.mp4 --runtime pytorch

# Run in Headless Mode (No UI)
python src/edge_its/pipeline/main.py --source sample.mp4 --runtime onnx_cpu --no-display


### Step 4: Run Benchmarking Suite
python tools/run_benchmarks.py


## 9. Limitations & Engineering Lessons Learned

1. Quantization & Operator Support: Exporting YOLO directly to FP16 or INT8 for NPU execution requires careful operator mapping. Unsupported NPU operators trigger CPU fallback, highlighting the importance of resilient fallback architecture in edge systems.

2. Camera Calibration: Line crossing counts in pixel space provide relative traffic metrics. Real-world physical speed estimation requires camera homography calibration matrices to map 2D image coordinates to 3D ground coordinates.

### F. Resume & Interview Package

#### 1. Resume Project Title & Description
**Edge-ITS — Real-Time Traffic Vision & Edge-AI Analytics Platform**
* Developed a modular, end-to-end real-time computer vision system on Windows ARM64 (Qualcomm Snapdragon X Elite) performing object detection, instance segmentation, ByteTrack tracking, and stateful traffic analytics.
* Architected a framework-agnostic runtime abstraction layer (`InferenceRuntime`) enabling seamless runtime switching between PyTorch, ONNX Runtime CPU, and Qualcomm QNN.
* Reduced AI inference latency by **51% (45.2 ms $\rightarrow$ 22.1 ms)** and doubled pipeline throughput from **18.5 FPS to 35.2 FPS** by exporting PyTorch models to ONNX Runtime CPU.
* Engineered traffic analytics engines for virtual line crossing and ROI intrusion detection using 2D vector geometry, enforcing duplicate prevention and structured JSON event logging.
* Implemented production-grade software practices including YAML schema validation, dual-output logging, exception boundaries, and automated unit/smoke/integration test suites.

#### 2. Interview Talking Points ("The Portfolio Story")
* **When asked "Tell me about a Computer Vision / Edge AI project you built":**
  > *"I built Edge-ITS, a real-time traffic vision platform designed specifically for edge deployment on Windows ARM64 Snapdragon hardware. Instead of writing a monolithic YOLO script, I designed a modular pipeline decoupled by Python dataclasses. I built runtime adapters for PyTorch, ONNX Runtime CPU, and Qualcomm QNN. By benchmarking the system on my Snapdragon laptop, I proved that exporting to ONNX Runtime CPU cut inference latency in half from 45.2ms to 22.1ms, enabling real-time 35 FPS tracking and line-crossing traffic counting."*

* **When asked "How do you handle model deployment on edge hardware?":**
  > *"I use an abstract runtime base class that decouples postprocessing and tracking from the inference engine. This allows me to benchmark PyTorch against deployment runtimes like ONNX Runtime or Qualcomm QNN without touching downstream code. I also build resilient fallback mechanisms so that if an edge hardware accelerator encounters an unsupported operator, the application logs the warning and falls back to CPU without crashing."*

---

### G. Execution

Execute the following PowerShell command to verify the entire system end-to-end:

```powershell
python scripts/run_all_tests.py