"""Home Dashboard entry point for the Fire & Smoke Detection System."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.metrics import get_experiments_dataframe, load_json_if_exists
from app.components.sidebar import render_sidebar
from src.utils.logging_utils import EventLogger

st.set_page_config(
    page_title="Fire & Smoke Detection System",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

cfg, conf, iou, detector = render_sidebar()

st.title("🔥 Fire & Smoke Detection System")
st.markdown(
    "**AI-Powered Computer Vision Platform for Early Visual Fire & Smoke Recognition**"
)
st.caption(
    "Real-Time Object Detection • Transfer Learning (YOLO) • Interactive Analytics & Event Logging"
)

exp_df = get_experiments_dataframe(cfg.metrics_json)
eda_summary = load_json_if_exists("outputs/eda_summary.json")
logger = EventLogger(cfg.event_log_csv)
events_df = logger.load_events()

best_map = f"{exp_df['mAP@0.5'].max():.3f}" if not exp_df.empty else "Pending Eval"
total_imgs = str(eda_summary.get("total_images", "N/A"))
model_state = "Active" if detector is not None else "Missing"

k1, k2, k3, k4 = st.columns(4)
k1.metric("Model Status", model_state, delta=cfg.architecture if detector else None)
k2.metric("Test mAP@0.5", best_map)
k3.metric("Curated Dataset Images", total_imgs)
k4.metric("Logged Alert Events", str(len(events_df)))

st.divider()

col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("Supported Detection Modes")
    st.markdown(
        """
        1. **Image Detection** — Upload images (`.jpg`, `.png`, `.webp`) or pick a built-in test sample, tune confidence thresholds, inspect bounding boxes, and download annotated results.
        2. **Video Detection** — Analyze recorded clips frame-by-frame with configurable frame striding, consecutive-frame alert debouncing, timeline charts, and annotated video export.
        3. **Live Camera Detection** — Capture snapshots via browser camera (works locally and on Streamlit Community Cloud) or stream from a local webcam where supported.
        4. **Model Performance** — Explore genuine test-split Precision, Recall, F1, mAP@0.5, confusion matrices, EDA charts, and model comparisons.
        """
    )

with col_right:
    st.subheader("System Architecture")
    st.markdown(
        """
        - **Input & Validation:** Checks file format, size, and frame readability.
        - **Preprocessing & Inference:** Resizes input and runs fine-tuned YOLO detection (`0: fire`, `1: smoke`).
        - **Postprocessing & Filtering:** Applies confidence thresholding & Non-Maximum Suppression.
        - **Alert & Logging Layer:** Debounces video alerts across consecutive frames and records metadata to `outputs/logs/events.csv`.
        """
    )

st.divider()

st.subheader("Recent Advisory Event Log")
if events_df.empty:
    st.info("No detection events logged yet. Run Image, Video, or Live Detection to record events.")
else:
    st.dataframe(events_df.tail(10).iloc[::-1], use_container_width=True, hide_index=True)

st.error(
    "**Important Safety Notice:** This application is an academic/research computer vision prototype. "
    "It detects visual patterns resembling fire or smoke—not heat, toxic gas, or combustion. "
    "It must **never** replace certified smoke detectors, fire alarms, sprinklers, or emergency response procedures.",
    icon="🛑",
)
