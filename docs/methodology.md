# Methodology

## 1. Problem Formulation
Visual fire and smoke recognition is formulated as a two-class object detection problem:

- `0`: `fire`
- `1`: `smoke`

Object detection provides spatial localization (bounding boxes) and confidence scores per instance, enabling both image-level inspection and temporal multi-frame alert debouncing in video streams.

## 2. Data Engineering Pipeline
1. **Ingestion (`src/data/download_dataset.py`):** Pulls annotated visual fire/smoke samples and normalizes class IDs to `{0: fire, 1: smoke}`.
2. **Quality Control (`src/data/clean_dataset.py`):**
   - Verifies image decoding and minimum spatial resolution.
   - Removes exact duplicates using SHA-256 checksums.
   - Flags near-duplicates using perceptual average hashing (aHash).
   - Validates and sanitizes YOLO bounding boxes (`0 <= xc, yc <= 1`, `0 < w, h <= 1`).
3. **Leakage-Free Splitting (`src/data/split_dataset.py`):** Splits unique images into 70% train, 20% validation, and 10% test stratified by class composition (`fire`, `smoke`, `both`, `negative`).
4. **Exploratory Data Analysis (`src/data/eda.py`):** Generates quantitative summaries and visualizations of split balance, class balance, image dimensions, box sizes, and spatial box-center heatmaps.

## 3. Model Training & Comparison
Two lightweight YOLO architectures (`YOLO11n` and `YOLOv8n`) are fine-tuned via transfer learning from COCO-pretrained checkpoints on the exact same train/val/test splits and hyperparameters, then evaluated on the held-out `test` split for Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, and CPU inference FPS.

## 4. Application & Alert Logic
The Streamlit application validates inputs, executes inference via `FireSmokeDetector`, overlays class-colored bounding boxes, debounces video alerts across consecutive frames (`AlertTracker`), and logs advisory events (`EventLogger`).
