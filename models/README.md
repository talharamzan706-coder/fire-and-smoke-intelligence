# Models Directory

This folder stores trained and validated YOLO checkpoints for the Fire & Smoke Detection System.

- `best.pt`: Primary fine-tuned object detection checkpoint (`0: fire`, `1: smoke`) used by the Streamlit application and inference pipelines.

> Note: Checkpoints are produced by `src/training/train.py` and evaluated on the untouched test split via `src/training/evaluate.py`.
