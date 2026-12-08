# 🔥 Fire & Smoke Detection System

### An AI-Powered Computer Vision Platform for Early Visual Fire and Smoke Recognition

<p align="center">
<strong>Real-Time Detection • Transfer Learning (YOLO) • Computer Vision • Interactive Streamlit Dashboard</strong>
</p>

> **Project Status:** Implemented, trained, evaluated on an untouched test split, verified with automated tests (`pytest`), and prepared for Streamlit Community Cloud deployment.

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Core Features](#-core-features)
3. [System Architecture](#-system-architecture)
4. [Dataset & Exploratory Data Analysis](#-dataset--exploratory-data-analysis)
5. [Model Development & Test Results](#-model-development--test-results)
6. [Interactive Streamlit Application](#-interactive-streamlit-application)
7. [Repository Structure](#-repository-structure)
8. [Installation & Local Setup](#-installation--local-setup)
9. [Usage & CLI Commands](#-usage--cli-commands)
10. [Testing & Quality Assurance](#-testing--quality-assurance)
11. [Deployment on Streamlit Community Cloud](#-deployment-on-streamlit-community-cloud)
12. [Limitations & Safety Disclaimer](#-limitations--safety-disclaimer)
13. [Documentation & License](#-documentation--license)

---

## 🔍 Project Overview

The **Fire & Smoke Detection System** is an end-to-end computer vision platform built with **PyTorch**, **Ultralytics YOLO**, **OpenCV**, and **Streamlit**. It detects and localizes visible `fire` (class `0`) and `smoke` (class `1`) across images, uploaded videos, and camera streams, while tracking advisory detection events with consecutive-frame debouncing.

The system addresses key visual recognition challenges—distinguishing flames and smoke from visually similar patterns like clouds, steam, dust, sunsets, and bright reflections—through curated data cleaning, leakage-free splitting, transfer learning, and quantitative test-set evaluation.

---

## 🌟 Core Features

| Feature | Implementation |
|---|---|
| **Image Detection** | Upload `.jpg/.jpeg/.png/.bmp/.webp` or test built-in samples, tune confidence/IoU thresholds, inspect bounding boxes, and download annotated PNGs |
| **Video Detection** | Frame-by-frame processing with configurable frame stride, consecutive-frame alert debouncing, timeline chart, and annotated MP4 export |
| **Live Camera Detection** | Browser camera snapshot capture (`st.camera_input`, works locally & on Streamlit Cloud) plus local OpenCV webcam streaming |
| **Model Performance & EDA** | Interactive dashboard displaying measured test metrics, per-class breakdowns, confusion matrices, training curves, and EDA plots |
| **Alerts & Event Logging** | Structured CSV logging (`event_id`, `timestamp`, `source_type`, `source_name`, `detected_class`, `confidence`, `bounding_box`, `review_status`) |
| **Input Validation** | Graceful rejection of empty, oversized, unsupported, or corrupted image/video files (`src/utils/validation.py`) |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Image / Video / Camera] --> B[Input Validation]
    B --> C[Frame Extraction & RGB Conversion]
    C --> D[YOLO11n Detector - models/best.pt]
    D --> E[Confidence & NMS Filtering]
    E --> F[Fire / Smoke Predictions]
    F --> G[Bounding Boxes & Confidence Labels]
    G --> H[Streamlit Dashboard Output]
    F --> I[Consecutive-Frame AlertTracker]
    I --> J[CSV EventLogger - outputs/logs/events.csv]
```

---

## 📊 Dataset & Exploratory Data Analysis

- **Source:** [Jimei Fire & Smoke YOLO Dataset (`betasecond/jimei-fire-smoke-yolo-dataset`)](https://huggingface.co/datasets/betasecond/jimei-fire-smoke-yolo-dataset) (Revision SHA: `90f21c5a71331900b8f01968bce77dd724099492`)
- **Curated Working Set:** **650 images** (1,035 bounding-box annotations) sampled deterministically (`seed=42`) from 10,463 upstream images.
- **Quality Control (`src/data/clean_dataset.py`):**
  - Scanned `650` images; retained `650` valid images (`0` corrupted, `0` exact SHA-256 duplicates, `80` near-duplicates flagged via aHash).
  - Verified all YOLO label rows satisfy `0 <= xc, yc <= 1` and `0 < w, h <= 1`.
- **Leakage-Free Split (70% / 20% / 10%):**

| Split | Images | Negative (Background) Images | Total Boxes | `fire` Boxes | `smoke` Boxes |
|---|---:|---:|---:|---:|---:|
| `train` | 455 | 21 | 723 | 544 | 179 |
| `val` | 130 | 6 | 207 | 158 | 49 |
| `test` | 65 | 3 | 105 | 83 | 22 |
| **Total** | **650** | **30** | **1,035** | **785** | **250** |

Detailed EDA charts are stored in `outputs/charts/` and documented in [docs/dataset_card.md](docs/dataset_card.md).

---

## 📈 Model Development & Test Results

Two lightweight Ultralytics architectures (**YOLO11n** and **YOLOv8n**) were fine-tuned via transfer learning on the **exact same splits** (`455` train / `130` val / `65` untouched test) using `imgsz=320`, `batch=16`, `epochs=6`, `seed=42`, on CPU (`Intel Core i5-10210U`, `torch 2.6.0+cpu`, `ultralytics 8.4.230`).

### Overall Untouched Test-Split Comparison

| Model | Pretrained Checkpoint | Image Size | Epochs | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Avg Latency (ms) | CPU FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **YOLO11n** *(Selected)* | `yolo11n.pt` | 320 | 6 | 0.3600 | **0.3439** | **0.3518** | **0.2592** | **0.1342** | 56.90 | 17.58 |
| **YOLOv8n** | `yolov8n.pt` | 320 | 6 | **0.3716** | 0.3204 | 0.3441 | 0.1719 | 0.0906 | **54.24** | **18.44** |

### Per-Class Test Metrics (`YOLO11n` — `models/best.pt`)

| Class | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| `fire` | 0.3616 | 0.5060 | 0.4218 | 0.4139 | 0.1958 |
| `smoke` | 0.3584 | 0.1818 | 0.2412 | 0.1045 | 0.0725 |

Full experiment analysis and training curves are available in [docs/results.md](docs/results.md) and [docs/model_card.md](docs/model_card.md).

---

## 🖥️ Interactive Streamlit Application

### Screenshots (Captured from Live Running App)

| Home Dashboard | Fire Image Detection |
|---|---|
| ![Home Dashboard](docs/screenshots/01_home_dashboard.png) | ![Image Detection Fire](docs/screenshots/02_image_detection_fire.png) |

| Video Detection Output | Model Performance & Analytics |
|---|---|
| ![Video Detection](docs/screenshots/04_video_detection.png) | ![Model Performance](docs/screenshots/06_model_performance.png) |

---

## 📦 Repository Structure

```text
Fire_and_Smoke_intelligence/
├── app/
│   ├── Home.py
│   ├── components/
│   │   ├── metrics.py
│   │   ├── sidebar.py
│   │   └── visualizer.py
│   └── pages/
│       ├── 1_Image_Detection.py
│       ├── 2_Video_Detection.py
│       ├── 3_Live_Detection.py
│       ├── 4_Model_Performance.py
│       └── 5_About.py
├── assets/
│   └── samples/                # Built-in sample images & demo video clip
├── config/
│   ├── data.yaml
│   └── settings.yaml
├── docs/
│   ├── dataset_card.md
│   ├── methodology.md
│   ├── model_card.md
│   ├── results.md
│   └── screenshots/
├── models/
│   ├── README.md
│   └── best.pt                 # Fine-tuned YOLO11n checkpoint (5.46 MB)
├── notebooks/
│   ├── 01_dataset_analysis.ipynb
│   ├── 02_data_visualization.ipynb
│   └── 03_model_experiments.ipynb
├── outputs/
│   ├── charts/                 # Generated EDA & evaluation charts
│   ├── logs/                   # Cleaning report & event CSV logs
│   ├── dataset_metadata.json
│   ├── eda_summary.json
│   └── metrics_summary.json
├── scripts/
│   ├── capture_screenshots.py
│   ├── prepare_data.py
│   └── run_experiments.py
├── src/
│   ├── config.py
│   ├── data/
│   ├── inference/
│   ├── training/
│   └── utils/
├── tests/
│   ├── test_app.py
│   ├── test_data.py
│   └── test_inference.py
├── .streamlit/config.toml
├── .vscode/
├── packages.txt
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── LICENSE
```

---

## 💻 Installation & Local Setup

### Prerequisites
- Python **3.12** (recommended for PyTorch, Ultralytics, and Streamlit Cloud compatibility)
- Git

### Setup Steps

```powershell
# 1. Create and activate virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install runtime dependencies (or requirements-dev.txt for pytest, ruff, jupyter)
pip install -r requirements.txt
```

> **Windows Note:** On fresh Windows machines without Microsoft Visual C++ Redistributable installed globally, `requirements.txt` installs `msvc-runtime`. If `torch` raises a `c10.dll` error, copy `.venv\Scripts\*.dll` into `.venv\Lib\site-packages\torch\lib\` or install Microsoft VC++ Redistributable (x64).

---

## ▶️ Usage & CLI Commands

### Launch the Streamlit Application
```bash
streamlit run app/Home.py
```

### Reproduce Data Preparation & EDA
```bash
python scripts/prepare_data.py
```

### Reproduce Model Training & Test Evaluation
```bash
python scripts/run_experiments.py
```

---

## 🧪 Testing & Quality Assurance

Run the full automated test suite (data pipeline, validation, alert debouncing, end-to-end YOLO image/video inference, and Streamlit multi-page `AppTest`) and Ruff linter:

```bash
pytest tests/ -v
ruff check src app tests scripts
```

---

## 🚀 Deployment on Streamlit Community Cloud

This repository is pre-configured for **Streamlit Community Cloud**:
- **Entry point:** `app/Home.py`
- **Python runtime:** `3.12`
- **System packages:** `packages.txt` (`libgl1`, `libglib2.0-0` for OpenCV on Linux)
- **Lightweight CPU PyTorch:** `requirements.txt` uses `--extra-index-url https://download.pytorch.org/whl/cpu` with `torch==2.6.0+cpu` and `opencv-python-headless`
- **Bundled Checkpoint:** `models/best.pt` (`5.46 MB`) and `assets/samples/` are ready for immediate out-of-the-box inference.

---

## ⚠️ Limitations & Safety Disclaimer

1. Detects **visual patterns**, not heat, toxic gas, or invisible combustion.
2. Smoke may be confused with clouds, fog, steam, or dust; bright orange lights or sunsets may trigger false positives.
3. Under the 6-epoch CPU baseline budget (`455` training images at `320px`), `smoke` recall (`0.1818`) is constrained by class imbalance (`250` vs `785` annotations).
4. Live OpenCV webcam capture (`cv2.VideoCapture`) requires local hardware; hosted cloud deployments should use the **Browser Camera** tab (`st.camera_input`).

**Safety Notice:** This system is an academic/research computer vision prototype and visual monitoring aid. It is **not** a certified fire alarm or life-safety system. Always maintain certified smoke detectors, fire alarms, sprinklers, and emergency response procedures.

---

## 📄 Documentation & License

- [Methodology](docs/methodology.md)
- [Dataset Card](docs/dataset_card.md)
- [Model Card](docs/model_card.md)
- [Experiment Results](docs/results.md)
- Licensed under the [MIT License](LICENSE).
